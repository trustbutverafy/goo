//! Spike: A SLAB FROM ITS MODES. Throwaway; it answers a question with numbers and decides nothing else.
//!
//! Question: spikes/light.rs made a slab of paint by doubling a very thin one thirty times, which costs 99
//! microseconds with four diffuse directions: far too much for every cell and band. Can the same slab be written
//! down from its modes, to rounding, with the beam's column and for paint that absorbs nothing; what does it cost;
//! and does the power absorbed in each layer of a stack add up with what is reflected to all that arrived?
//!
//! The slab. In fluxes F (down) and G (up) over N streams, with t the optical depth,
//!     F' = -A F + B G,   G' = A G - B F,   A = (1 - (omega/2) W P++) / mu,   B = (omega/2) W P+- / mu
//! (W the weights, P++ and P+- the phase function between streams of the same and of opposite sense). The sum
//! s = F + G and the difference d = F - G obey s' = -X d, d' = -Y s with X = A + B, Y = A - B, so s'' = X Y s:
//! N modes cosh and sinh of k t, k^2 the eigenvalues of X Y. With one stream k^2 = K (K + 2 S): Kubelka and Munk.
//! Scaled by D = diag(sqrt(w mu)), X and Y are symmetric and positive (P and Q below), so with P = L L^T
//! (Cholesky) the eigenproblem is the symmetric one of L^T Q L = U k^2 U^T, by Jacobi's rotations. A slab is
//! symmetric, so light arriving alike on both faces, and light arriving opposite, are two half problems:
//!     R + T = (1 + Ce)^-1 (1 - Ce),   R - T = (1 + Co)^-1 (1 - Co),   C = H diag(f) H^T,   H = L^-T U
//! with f = k tanh(k tau / 2) for the first and k coth(k tau / 2) for the second, both finite at k = 0 (paint that
//! absorbs nothing), and 1 + C symmetric and positive, solved without exchanges. So the modes (L, U, k) come from
//! the paint's scattering alone; the thickness enters through N hyperbolic tangents.
//! The beam, e^(-t / mu0) inside the slab, feeds the streams; its column is a particular solution in that
//! exponential (one more solve in the same modes) plus the slab's own R and T applied to what the particular
//! solution has at the two faces.
//! The ledger: in a stack, the light crossing each interface down and up comes from the product of what is above
//! and the product of what is below; a layer has absorbed what entered it less what left.
//!
//! Usage: modes
//!
//! RESULT (2026-11-17, a busy machine; the same digits built for the baseline and for this CPU):
//!   1  One diffuse direction from its mode is Kubelka and Munk's closed form to 1.4e-16, over eight slabs from
//!      1e-6 to 5,000 thick, one of them absorbing nothing.
//!   2  With 1, 2, 4 and 8 directions the slab from its modes and the slab by doubling agree to 4e-8 to 1.4e-7
//!      in every entry, the beam's column included: that is the doubling's own accuracy. Jacobi's rotations
//!      take 3 sweeps for four directions and 4 for eight.
//!   3  A surface over a glaze over a body over a matte ground under the beam: reflected + absorbed in each
//!      layer + out below is 1 to 2e-16, with 1, 4 and 8 directions; the reflected power from the light at the
//!      top interface is the stack's own product's, to the digits printed; the surface absorbs 1e-16.
//!      (Four directions: reflected 0.0689, glaze 0.368, body 0.552, ground 0.011.)
//!   4  Cost with these allocated matrices, one thread, microseconds: a paint's modes 0.8, 2.3, 10 for 1, 2, 4
//!      directions; a slab from them 2.1, 2.7, 6.2; the same slab by doubling 37, 48, 122.
//! READING: the slab is its modes, exactly, and paint that absorbs nothing needs no special case. A paint's modes
//!   depend on its scattering alone, so they are worked once for a composition and a band; the thickness and the
//!   beam's direction then cost two small symmetric solves and a few hyperbolic tangents. The ledger needs
//!   nothing but the products above and below each interface. The costs here are mostly this spike's allocation
//!   of every small matrix (one direction costs 2 us where the closed form is tens of ns): the count of
//!   arithmetic at four directions is about 600 operations and 8 exponentials for a slab from its modes, which
//!   fixed-size code should do in well under a microsecond. That is the first thing the lasting code measures.
//! NOT SHOWN: the cost in fixed-size arithmetic, in lanes; Jacobi with a fixed number of sweeps and no branches
//!   (lanes need it); the beam's direction falling exactly on a mode (1 / mu0 = k: the particular solution's
//!   divisor is zero there); everything light.rs did not show.
use std::time::Instant;

/// n x n, in rows.
#[derive(Clone)]
struct M {
    n: usize,
    a: Vec<f64>,
}

impl M {
    fn zero(n: usize) -> M {
        M { n, a: vec![0.0; n * n] }
    }
    fn one(n: usize) -> M {
        let mut m = M::zero(n);
        for i in 0..n {
            m.a[i * n + i] = 1.0;
        }
        m
    }
    fn at(&self, i: usize, j: usize) -> f64 {
        self.a[i * self.n + j]
    }
    fn set(&mut self, i: usize, j: usize, v: f64) {
        self.a[i * self.n + j] = v;
    }
    fn add(&mut self, i: usize, j: usize, v: f64) {
        self.a[i * self.n + j] += v;
    }
    fn mul(&self, o: &M) -> M {
        let n = self.n;
        let mut r = M::zero(n);
        for i in 0..n {
            for k in 0..n {
                let x = self.a[i * n + k];
                if x != 0.0 {
                    for j in 0..n {
                        r.a[i * n + j] += x * o.a[k * n + j];
                    }
                }
            }
        }
        r
    }
    fn plus(&self, o: &M) -> M {
        M { n: self.n, a: self.a.iter().zip(&o.a).map(|(x, y)| x + y).collect() }
    }
    /// (1 - self)^-1, by elimination without exchanges: 1 - R'R is dominated by its diagonal for layers that
    /// lose power.
    fn one_less_inverse(&self) -> M {
        let n = self.n;
        let mut a = M::one(n);
        for (x, y) in a.a.iter_mut().zip(&self.a) {
            *x -= y;
        }
        let mut inv = M::one(n);
        for c in 0..n {
            let p = 1.0 / a.a[c * n + c];
            for j in 0..n {
                a.a[c * n + j] *= p;
                inv.a[c * n + j] *= p;
            }
            for r in 0..n {
                if r != c {
                    let f = a.a[r * n + c];
                    if f != 0.0 {
                        for j in 0..n {
                            a.a[r * n + j] -= f * a.a[c * n + j];
                            inv.a[r * n + j] -= f * inv.a[c * n + j];
                        }
                    }
                }
            }
        }
        inv
    }
    fn farthest(&self, o: &M) -> f64 {
        self.a.iter().zip(&o.a).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
    }
}

/// A layer: what it does to light from above (r, t) and from below (rp, tp).
#[derive(Clone)]
struct Layer {
    r: M,
    t: M,
    rp: M,
    tp: M,
}

/// `top` over `below`.
fn star(top: &Layer, below: &Layer) -> Layer {
    let down = top.rp.mul(&below.r).one_less_inverse(); // light bouncing between the two, counted from above
    let up = below.r.mul(&top.rp).one_less_inverse();
    Layer {
        r: top.r.plus(&top.tp.mul(&below.r).mul(&down).mul(&top.t)),
        t: below.t.mul(&down).mul(&top.t),
        rp: below.rp.plus(&below.t.mul(&top.rp).mul(&up).mul(&below.tp)),
        tp: top.tp.mul(&up).mul(&below.tp),
    }
}

/// The share of power a layer keeps or passes on, at most, over every way light can arrive from above or below,
/// less one: nothing above rounding for a layer that only loses.
fn gained(l: &Layer) -> f64 {
    let n = l.r.n;
    let mut worst = f64::NEG_INFINITY;
    for j in 0..n {
        let down: f64 = (0..n).map(|i| l.r.at(i, j) + l.t.at(i, j)).sum();
        let up: f64 = (0..n).map(|i| l.rp.at(i, j) + l.tp.at(i, j)).sum();
        worst = worst.max(down - 1.0).max(up - 1.0);
    }
    worst
}

/// The N directions and weights of Gauss and Legendre on (0, 1).
fn directions(n: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut mu, mut w) = (vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        for _ in 0..100 {
            let (p, dp) = legendre_with_slope(n, x);
            let dx = p / dp;
            x -= dx;
            if dx.abs() < 1e-16 {
                break;
            }
        }
        let (_, dp) = legendre_with_slope(n, x);
        mu[n - 1 - i] = 0.5 * (x + 1.0);
        w[n - 1 - i] = 1.0 / ((1.0 - x * x) * dp * dp);
    }
    (mu, w)
}
fn legendre_with_slope(n: usize, x: f64) -> (f64, f64) {
    let (mut p0, mut p1) = (1.0, x);
    for l in 2..=n {
        let p2 = ((2 * l - 1) as f64 * x * p1 - (l - 1) as f64 * p0) / l as f64;
        p0 = p1;
        p1 = p2;
    }
    if n == 0 {
        return (1.0, 0.0);
    }
    (p1, n as f64 * (x * p1 - p0) / (x * x - 1.0))
}
/// P_0 .. P_{count-1} at x.
fn legendres(count: usize, x: f64) -> Vec<f64> {
    let mut p = vec![1.0; count];
    if count > 1 {
        p[1] = x;
    }
    for l in 2..count {
        p[l] = ((2 * l - 1) as f64 * x * p[l - 1] - (l - 1) as f64 * p[l - 2]) / l as f64;
    }
    p
}

/// A slab of optical thickness `tau`, scattering share `omega`, Henyey-Greenstein asymmetry `g`, for N streams
/// and a beam inside it at `mu0`. Returns the layer and how many doublings it took.
fn slab(n: usize, tau: f64, omega: f64, g: f64, mu0: f64) -> (Layer, u32) {
    let (mu, w) = directions(n);
    let terms = 2 * n;
    // delta-M: the forward peak the streams cannot hold goes on unscattered
    let f = g.powi(terms as i32);
    let chi: Vec<f64> = (0..terms).map(|l| (g.powi(l as i32) - f) / (1.0 - f)).collect();
    let (tau, omega) = ((1.0 - omega * f) * tau, (1.0 - f) * omega / (1.0 - omega * f));
    let phase = |a: f64, b: f64| -> f64 {
        let (pa, pb) = (legendres(terms, a), legendres(terms, b));
        (0..terms).map(|l| (2 * l + 1) as f64 * chi[l] * pa[l] * pb[l]).sum()
    };
    // every column's direction: the streams, then the beam
    let from: Vec<f64> = mu.iter().copied().chain(std::iter::once(mu0)).collect();
    let steepest = from.iter().fold(0.0f64, |m, x| m.max(1.0 / x));
    let doublings = ((tau * steepest * 1048576.0).log2().ceil().max(0.0)) as u32;
    let d = tau / 2f64.powi(doublings as i32);
    let m = n + 1;
    let (mut r, mut t) = (M::zero(m), M::zero(m));
    for (j, &muj) in from.iter().enumerate() {
        t.set(j, j, 1.0 - d / muj);
        for i in 0..n {
            t.add(i, j, d * 0.5 * omega * w[i] * phase(mu[i], muj) / muj);
            r.add(i, j, d * 0.5 * omega * w[i] * phase(-mu[i], muj) / muj);
        }
    }
    let mut layer = Layer { r: r.clone(), t: t.clone(), rp: r, tp: t };
    for _ in 0..doublings {
        layer = star(&layer, &layer);
    }
    (layer, doublings)
}

/// Fresnel's reflectance of unpolarised light arriving at cosine `mu` from index 1 onto relative index `m`.
fn fresnel(m: f64, mu: f64) -> f64 {
    let s2 = (1.0 - mu * mu) / (m * m);
    if s2 >= 1.0 {
        return 1.0;
    }
    let mt = (1.0 - s2).sqrt();
    let (rs, rp) = ((mu - m * mt) / (mu + m * mt), (m * mu - mt) / (m * mu + mt));
    0.5 * (rs * rs + rp * rp)
}

/// A smooth surface between air above and index `index` below, for N streams and a beam arriving at `mu_out`.
/// Returns the layer and the beam's cosine inside.
fn surface(n: usize, index: f64, mu_out: f64) -> (Layer, f64) {
    let (_, w) = directions(n);
    // each stream's cell of directions, in mu; light even over a cell is even in mu^2
    let mut edge = vec![0.0; n + 1];
    for i in 0..n {
        edge[i + 1] = edge[i] + w[i];
    }
    edge[n] = 1.0;
    let cell_of = |s: f64| (0..n).find(|&k| s.sqrt() < edge[k + 1]).unwrap_or(n - 1);
    let m = n + 1;
    let (mut r, mut t, mut rp, mut tp) = (M::zero(m), M::zero(m), M::zero(m), M::zero(m));
    let samples = 512;
    for j in 0..n {
        let (lo, hi) = (edge[j] * edge[j], edge[j + 1] * edge[j + 1]);
        for q in 0..samples {
            let share = 1.0 / samples as f64;
            // from above: s outside lands at 1 - (1 - s) / n^2 inside
            let s = lo + (hi - lo) * (q as f64 + 0.5) / samples as f64;
            let f = fresnel(index, s.sqrt());
            r.add(j, j, share * f);
            t.add(cell_of(1.0 - (1.0 - s) / (index * index)), j, share * (1.0 - f));
            // from below: beyond the critical angle everything returns
            let out = 1.0 - index * index * (1.0 - s);
            if out <= 0.0 {
                rp.add(j, j, share);
            } else {
                let f = fresnel(index, out.sqrt());
                rp.add(j, j, share * f);
                tp.add(cell_of(out), j, share * (1.0 - f));
            }
        }
    }
    // the beam: mirrored above, bent below; a beam from below does not arise in these scenes (matte ground)
    let f = fresnel(index, mu_out);
    r.set(n, n, f);
    t.set(n, n, 1.0 - f);
    rp.set(n, n, 1.0);
    (Layer { r, t, rp, tp }, (1.0 - (1.0 - mu_out * mu_out) / (index * index)).sqrt())
}

/// A matte ground reflecting the share `rho` of all that reaches it, evenly over directions.
fn ground(n: usize, rho: f64) -> Layer {
    let (mu, w) = directions(n);
    let m = n + 1;
    let mut r = M::zero(m);
    for j in 0..m {
        for i in 0..n {
            r.set(i, j, rho * 2.0 * w[i] * mu[i]);
        }
    }
    Layer { r, t: M::zero(m), rp: M::zero(m), tp: M::zero(m) }
}


/// The modes of a paint for N streams: all of a slab that does not depend on its thickness or on the beam.
struct Modes {
    n: usize,
    mu: Vec<f64>,
    w: Vec<f64>,
    /// After delta-M: the share of optical thickness that remains, the scattering share, the phase moments.
    kept: f64,
    omega: f64,
    chi: Vec<f64>,
    /// P = L L^T (lower), the eigenvectors U and k of L^T Q L, and H = L^-T U.
    p: M,
    l: M,
    u: M,
    k: Vec<f64>,
    h: M,
    sweeps: u32,
}

fn phase_of(chi: &[f64], a: f64, b: f64) -> f64 {
    let (pa, pb) = (legendres(chi.len(), a), legendres(chi.len(), b));
    (0..chi.len()).map(|l| (2 * l + 1) as f64 * chi[l] * pa[l] * pb[l]).sum()
}

fn modes(n: usize, omega: f64, g: f64) -> Modes {
    let (mu, w) = directions(n);
    let terms = 2 * n;
    let f = g.powi(terms as i32);
    let chi: Vec<f64> = (0..terms).map(|l| (g.powi(l as i32) - f) / (1.0 - f)).collect();
    let (kept, omega) = (1.0 - omega * f, (1.0 - f) * omega / (1.0 - omega * f));
    // P and Q: X and Y made symmetric
    let (mut p, mut q) = (M::zero(n), M::zero(n));
    for i in 0..n {
        for j in 0..n {
            let scale = 0.5 * omega * (w[i] * w[j] / (mu[i] * mu[j])).sqrt();
            let (same, opposite) = (phase_of(&chi, mu[i], mu[j]), phase_of(&chi, -mu[i], mu[j]));
            let unit = if i == j { 1.0 / mu[i] } else { 0.0 };
            p.set(i, j, unit - scale * (same - opposite));
            q.set(i, j, unit - scale * (same + opposite));
        }
    }
    // P = L L^T
    let mut l = M::zero(n);
    for j in 0..n {
        let d = p.at(j, j) - (0..j).map(|k| l.at(j, k) * l.at(j, k)).sum::<f64>();
        l.set(j, j, d.sqrt());
        for i in j + 1..n {
            let v = p.at(i, j) - (0..j).map(|k| l.at(i, k) * l.at(j, k)).sum::<f64>();
            l.set(i, j, v / l.at(j, j));
        }
    }
    // L^T Q L, and its eigenvalues and vectors by Jacobi's rotations
    let lt = transpose(&l);
    let mut s = lt.mul(&q).mul(&l);
    let mut u = M::one(n);
    let mut sweeps = 0;
    for _ in 0..30 {
        let off: f64 = (0..n).flat_map(|i| (0..i).map(move |j| (i, j))).map(|(i, j)| s.at(i, j).abs()).sum();
        let size: f64 = (0..n).map(|i| s.at(i, i).abs()).sum();
        if off <= 4e-16 * size {
            break;
        }
        sweeps += 1;
        for a in 0..n {
            for b in a + 1..n {
                if s.at(a, b) == 0.0 {
                    continue;
                }
                let theta = (s.at(b, b) - s.at(a, a)) / (2.0 * s.at(a, b));
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let (c, sn) = (1.0 / (t * t + 1.0).sqrt(), t / (t * t + 1.0).sqrt());
                for k in 0..n {
                    let (x, y) = (s.at(k, a), s.at(k, b));
                    s.set(k, a, c * x - sn * y);
                    s.set(k, b, sn * x + c * y);
                }
                for k in 0..n {
                    let (x, y) = (s.at(a, k), s.at(b, k));
                    s.set(a, k, c * x - sn * y);
                    s.set(b, k, sn * x + c * y);
                }
                for k in 0..n {
                    let (x, y) = (u.at(k, a), u.at(k, b));
                    u.set(k, a, c * x - sn * y);
                    u.set(k, b, sn * x + c * y);
                }
            }
        }
    }
    let k: Vec<f64> = (0..n).map(|i| s.at(i, i).max(0.0).sqrt()).collect();
    // H = L^-T U: back substitution, column by column
    let mut h = M::zero(n);
    for c in 0..n {
        for i in (0..n).rev() {
            let v = u.at(i, c) - (i + 1..n).map(|j| l.at(j, i) * h.at(j, c)).sum::<f64>();
            h.set(i, c, v / l.at(i, i));
        }
    }
    Modes { n, mu, w, kept, omega, chi, p, l, u, k, h, sweeps }
}

fn transpose(m: &M) -> M {
    let mut t = M::zero(m.n);
    for i in 0..m.n {
        for j in 0..m.n {
            t.set(i, j, m.at(j, i));
        }
    }
    t
}

/// (1 + C)^-1 (1 - C) for a symmetric positive C.
fn response(c: &M) -> M {
    let n = c.n;
    let mut minus = M::zero(n);
    for (x, y) in minus.a.iter_mut().zip(&c.a) {
        *x = -y;
    }
    let inverse = minus.one_less_inverse(); // (1 + C)^-1
    let mut less = M::one(n);
    for (x, y) in less.a.iter_mut().zip(&c.a) {
        *x -= y;
    }
    inverse.mul(&less)
}

/// The slab of optical thickness `tau` of a paint with these modes, with a beam inside it at `mu0`.
fn slab_from(m: &Modes, tau: f64, mu0: f64) -> Layer {
    let n = m.n;
    let tau = m.kept * tau;
    let half = |f: &dyn Fn(f64) -> f64| {
        let mut c = M::zero(n);
        for i in 0..n {
            for j in 0..n {
                c.set(i, j, (0..n).map(|e| m.h.at(i, e) * f(m.k[e]) * m.h.at(j, e)).sum());
            }
        }
        response(&c)
    };
    let even = half(&|k| {
        let x = 0.5 * k * tau;
        if x < 1e-4 { k * x * (1.0 - x * x / 3.0) } else { k * x.tanh() }
    });
    let odd = half(&|k| {
        let x = 0.5 * k * tau;
        if x < 1e-4 { (2.0 / tau) * (1.0 + x * x / 3.0) } else { k / x.tanh() }
    });
    // back from the symmetric scale to fluxes: R_ij = d_i Rhat_ij / d_j, d = sqrt(w mu)
    let d: Vec<f64> = (0..n).map(|i| (m.w[i] * m.mu[i]).sqrt()).collect();
    let (mut r, mut t) = (M::zero(n + 1), M::zero(n + 1));
    for i in 0..n {
        for j in 0..n {
            r.set(i, j, 0.5 * (even.at(i, j) + odd.at(i, j)) * d[i] / d[j]);
            t.set(i, j, 0.5 * (even.at(i, j) - odd.at(i, j)) * d[i] / d[j]);
        }
    }
    // the beam: what it feeds the streams going on (a) and coming back (b), on the symmetric scale
    let a: Vec<f64> = (0..n).map(|i| 0.5 * m.omega * m.w[i] * phase_of(&m.chi, m.mu[i], mu0) / mu0 / d[i]).collect();
    let b: Vec<f64> = (0..n).map(|i| 0.5 * m.omega * m.w[i] * phase_of(&m.chi, -m.mu[i], mu0) / mu0 / d[i]).collect();
    let apply = |mat: &M, v: &[f64]| -> Vec<f64> { (0..n).map(|i| (0..n).map(|j| mat.at(i, j) * v[j]).sum()).collect() };
    let forward = |v: &[f64]| -> Vec<f64> {
        // L^-1 v
        let mut y = vec![0.0; n];
        for i in 0..n {
            y[i] = (v[i] - (0..i).map(|j| m.l.at(i, j) * y[j]).sum::<f64>()) / m.l.at(i, i);
        }
        y
    };
    let backward = |v: &[f64]| -> Vec<f64> {
        // L^-T v
        let mut y = vec![0.0; n];
        for i in (0..n).rev() {
            y[i] = (v[i] - (i + 1..n).map(|j| m.l.at(j, i) * y[j]).sum::<f64>()) / m.l.at(i, i);
        }
        y
    };
    let sum_ab: Vec<f64> = (0..n).map(|i| a[i] + b[i]).collect();
    let dif_ab: Vec<f64> = (0..n).map(|i| a[i] - b[i]).collect();
    let p_sum = apply(&m.p, &sum_ab);
    let rhs: Vec<f64> = (0..n).map(|i| dif_ab[i] / mu0 + p_sum[i]).collect();
    // sigma = L U diag(1 / (k^2 - 1 / mu0^2)) U^T L^-1 rhs
    let y = forward(&rhs);
    let z: Vec<f64> = (0..n).map(|e| (0..n).map(|i| m.u.at(i, e) * y[i]).sum::<f64>() / (m.k[e] * m.k[e] - 1.0 / (mu0 * mu0))).collect();
    let uz: Vec<f64> = (0..n).map(|i| (0..n).map(|e| m.u.at(i, e) * z[e]).sum()).collect();
    let sigma = apply(&m.l, &uz);
    let delta = backward(&forward(&(0..n).map(|i| sigma[i] / mu0 + dif_ab[i]).collect::<Vec<f64>>()));
    // the particular solution's fluxes at the two faces, as fluxes; then the slab's own R and T answer them
    let through = (-tau / mu0).exp();
    let down0: Vec<f64> = (0..n).map(|i| 0.5 * (sigma[i] + delta[i]) * d[i]).collect();
    let up0: Vec<f64> = (0..n).map(|i| 0.5 * (sigma[i] - delta[i]) * d[i]).collect();
    for i in 0..n {
        let answer_up: f64 = (0..n).map(|j| r.at(i, j) * down0[j] + t.at(i, j) * through * up0[j]).sum();
        let answer_down: f64 = (0..n).map(|j| t.at(i, j) * down0[j] + r.at(i, j) * through * up0[j]).sum();
        r.set(i, n, up0[i] - answer_up);
        t.set(i, n, through * down0[i] - answer_down);
    }
    t.set(n, n, through);
    Layer { r: r.clone(), t: t.clone(), rp: r, tp: t }
}

/// The power absorbed in each layer of a stack lit from above by `light`, the power reflected, and the power
/// leaving below: from the light crossing each interface.
fn ledger(layers: &[Layer], light: &[f64]) -> (Vec<f64>, f64, f64) {
    let n = light.len();
    let apply = |m: &M, v: &[f64]| -> Vec<f64> { (0..n).map(|i| (0..n).map(|j| m.at(i, j) * v[j]).sum()).collect() };
    let nothing = Layer { r: M::zero(n), t: M::one(n), rp: M::zero(n), tp: M::one(n) };
    // above[j]: everything over interface j; below[j]: everything under it
    let mut above = vec![nothing.clone()];
    for l in layers {
        above.push(star(above.last().unwrap(), l));
    }
    let mut below = vec![nothing; layers.len() + 1];
    for j in (0..layers.len()).rev() {
        below[j] = star(&layers[j], &below[j + 1]);
    }
    let crossing: Vec<(Vec<f64>, Vec<f64>)> = (0..=layers.len())
        .map(|j| {
            let down = apply(&above[j].rp.mul(&below[j].r).one_less_inverse(), &apply(&above[j].t, light));
            let up = apply(&below[j].r, &down);
            (down, up)
        })
        .collect();
    let power = |v: &[f64]| v.iter().sum::<f64>();
    let absorbed = (0..layers.len()).map(|j| power(&crossing[j].0) + power(&crossing[j + 1].1) - power(&crossing[j].1) - power(&crossing[j + 1].0)).collect();
    (absorbed, power(&crossing[0].1), power(&crossing[layers.len()].0))
}

fn main() {
    // 1. one stream against Kubelka and Munk, now to rounding
    println!("1  one diffuse direction from its mode, against Kubelka and Munk's closed form");
    let mut worst = 0.0f64;
    for (tau, omega, g) in [(200.0, 0.99995, 0.55), (60.0, 0.80, 0.70), (0.5, 0.30, 0.80), (3.0, 0.9999, 0.55), (0.01, 0.5, 0.0), (20.0, 1.0, 0.3), (1e-6, 0.9, 0.5), (5000.0, 0.999, 0.9)] {
        let l = slab_from(&modes(1, omega, g), tau, 0.7);
        let f = g * g;
        let (t1, o1, g1) = ((1.0 - omega * f) * tau, (1.0 - f) * omega / (1.0 - omega * f), (g - f) / (1.0 - f));
        let (k, s) = (2.0 * (1.0 - o1) * t1, o1 * t1 * (1.0 - 0.75 * g1));
        let x = (k * (k + 2.0 * s)).sqrt();
        let u = if x > 1e-4 { x.tanh() / x } else { 1.0 - x * x / 3.0 };
        let den = 1.0 + (k + s) * u;
        let (r, t) = (s * u / den, 1.0 / (x.cosh() * den));
        worst = worst.max((l.r.at(0, 0) - r).abs()).max((l.t.at(0, 0) - t).abs());
    }
    println!("   farthest over eight slabs, from 1e-6 to 5,000 thick, one of them absorbing nothing: {worst:.1e}");

    // 2. the modes against doubling, beam and all
    println!("2  a slab from its modes against the same slab by doubling (which is first order in its thin first slab: 1e-6 or so)");
    for n in [1, 2, 4, 8] {
        let mut far = (0.0f64, 0.0f64);
        let mut sweeps = 0;
        for (tau, omega, g) in [(200.0, 0.99995, 0.55), (60.0, 0.80, 0.70), (0.5, 0.30, 0.80), (3.0, 0.9999, 0.55), (20.0, 1.0, 0.3)] {
            let m = modes(n, omega, g);
            sweeps = sweeps.max(m.sweeps);
            let (a, (b, _)) = (slab_from(&m, tau, 0.85), slab(n, tau, omega, g, 0.85));
            for i in 0..=n {
                for j in 0..=n {
                    let apart = (a.r.at(i, j) - b.r.at(i, j)).abs().max((a.t.at(i, j) - b.t.at(i, j)).abs());
                    if j < n {
                        far.0 = far.0.max(apart);
                    } else {
                        far.1 = far.1.max(apart);
                    }
                }
            }
        }
        println!("   {n} direction(s): the streams' entries {:.1e} apart at most, the beam's column {:.1e}; Jacobi took {sweeps} sweeps at most", far.0, far.1);
    }

    // 3. the ledger of a stack
    println!("3  a surface over a glaze over a body over a matte ground, lit by the beam at 45 degrees: where the power goes");
    for n in [1, 4, 8] {
        let (top, mu_in) = surface(n, 1.5, std::f64::consts::FRAC_1_SQRT_2);
        let layers = [top, slab_from(&modes(n, 0.30, 0.80), 0.5, mu_in), slab_from(&modes(n, 0.80, 0.70), 6.0, mu_in), ground(n, 0.8)];
        let mut light = vec![0.0; n + 1];
        light[n] = 1.0;
        let (absorbed, reflected, through) = ledger(&layers, &light);
        let whole = layers.iter().skip(1).fold(layers[0].clone(), |acc, l| star(&acc, l));
        let direct: f64 = (0..=n).map(|i| whole.r.at(i, n)).sum();
        println!(
            "   {n} direction(s): reflected {reflected:.6} (the stack's own product says {direct:.6}); absorbed: surface {:.1e}, glaze {:.6}, body {:.6}, ground {:.6}; out below {through:.1e}; all of it less one: {:.1e}",
            absorbed[0], absorbed[1], absorbed[2], absorbed[3], reflected + absorbed.iter().sum::<f64>() + through - 1.0
        );
    }

    // 4. the cost
    println!("4  the cost in microseconds, one thread, plain matrices: a paint's modes; a slab from them; against doubling");
    for n in [1, 2, 4, 8] {
        let reps = 20000;
        let mut keep = 0.0;
        let t = Instant::now();
        for r in 0..reps {
            keep += modes(n, 0.80 + r as f64 * 1e-9, 0.70).k[0];
        }
        let modes_us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
        let m = modes(n, 0.80, 0.70);
        let t = Instant::now();
        for r in 0..reps {
            keep += slab_from(&m, 60.0 + r as f64 * 1e-6, 0.85).r.at(0, 0);
        }
        let slab_us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
        let t = Instant::now();
        for r in 0..20 {
            keep += slab(n, 60.0 + r as f64 * 1e-6, 0.80, 0.70, 0.85).0.r.at(0, 0);
        }
        let doubling_us = t.elapsed().as_secs_f64() * 1e6 / 20.0;
        println!("   {n} direction(s): modes {modes_us:7.2}, a slab from them {slab_us:7.2}, by doubling {doubling_us:8.2}    [{keep:.3}]");
    }
}
