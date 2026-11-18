//! Spike: ONE ALGEBRA FOR LIGHT. Throwaway; it answers a question with numbers and decides nothing else.
//!
//! Question: can every layer a painting has (a smooth surface, a slab of paint, the ground) be one kind of object,
//! an operator on light arriving in a beam and in N diffuse directions each way, composed by one product; does
//! that object with one diffuse direction give the classic two-flux (Kubelka and Munk) slab; is the product a
//! lawful monoid that loses no power; and how much do more directions change what a camera would read, at what
//! cost? goo's Python engine has one diffuse direction each way, no beam inside the film, and makes its pictures
//! from the diffuse part alone.
//!
//! The object. Light crossing a horizontal plane is a list of fluxes (power per area): N diffuse streams, which
//! are the Gauss-Legendre directions mu_i = cos(angle) on (0, 1) with weights w_i, and one beam, a single exact
//! direction. A layer is four matrices: R and T for light arriving from above (reflected back up, sent on down),
//! R' and T' from below. Two layers compose by the star product (Redheffer):
//!     R = R1 + T1' R2 (1 - R1' R2)^-1 T1        T = T2 (1 - R1' R2)^-1 T1        and the mirror images.
//! A slab of paint is the star-power of a very thin slab of itself, by doubling: the thin slab is the transfer
//! equation's first-order step, in fluxes,
//!     T_ij = delta_ij (1 - d / mu_j) + d (omega / 2) w_i p(mu_i, mu_j) / mu_j        R_ij = d (omega / 2) w_i p(-mu_i, mu_j) / mu_j
//! with d its optical thickness, omega the share of extinction that is scattering and p the phase function
//! (Henyey and Greenstein's, its forward peak moved into the unscattered light as Wiscombe's delta-M does). The
//! beam is one more column (it is scattered into the streams) and a row that only itself feeds (nothing is
//! scattered into an exact direction). A smooth surface is Fresnel's: a stream is taken as even over its cell of
//! directions; refraction maps mu^2 linearly (Snell), so the cells outside land on the cells inside by plain
//! overlap, and what lies beyond the critical angle inside is reflected whole. The ground reflects a share rho of
//! what reaches it, evenly over directions.
//!
//! Scenes: a surface of index 1.5 over a slab over a ground, four slabs: a thick white (optical thickness 200,
//! omega 0.99995, g 0.55, ground 0.5), a red earth (60, 0.80, 0.70, ground 0.8), a thin glaze (0.5, 0.30, 0.80,
//! ground 0.85), a thin white wash over dark (3, 0.9999, 0.55, ground 0.1). Read: the reflectance under even
//! light from every direction; and under a beam at 45 degrees, the whole reflectance, the mirror part, and the
//! radiance toward the stream nearest the normal as a share of a perfect matte white's (what a camera in front
//! reads). With 1, 2, 4 and 8 diffuse directions, against 16.
//!
//! Usage: light
//!
//! RESULT (2026-11-17; the same digits built for the baseline and for this CPU):
//!   1  One diffuse direction is Kubelka and Munk's slab: R and T agree with the closed form to 1.2e-7 over six
//!      slabs from thin to thick. (That distance is this spike's thin first slab, first order in its thickness;
//!      not the algebra's.)
//!   2  The product is a monoid and loses no power: two bracketings of surface, glaze, body and ground agree to
//!      6e-17 for 1, 2, 4 and 8 directions; the empty layer changes nothing, exactly; a glaze over a body differs
//!      from the body over the glaze by 0.08 to 0.15; the surface gives back all it takes to 9e-16 and no layer
//!      or stack yields more than arrives.
//!   3  Directions matter. Reflectance under even light, as the difference from 16 directions:
//!                                 16 directions   Python's two fluxes   1        2        4        8
//!        a thick white              0.9439          +0.0003          +0.0119  +0.0023  +0.0006  +0.0001
//!        a red earth                0.1307          +0.0255          +0.0522  +0.0035  -0.0011  -0.0002
//!        a thin glaze               0.2489          -0.0670          -0.0656  -0.0109  -0.0039  -0.0011
//!        a thin white wash on dark  0.3377          +0.0372          +0.1164  +0.0277  +0.0042  +0.0014
//!      ("Python's two fluxes" is its coefficients K = 2 mu_a, S = 3/4 mu_s (1 - g) with Saunderson's surface,
//!      worked here, not the engine run. "1" is one direction with the plain coefficients the streams imply.)
//!      Toward a camera in front, under a beam at 45 degrees, as a share of a matte white's radiance, the
//!      difference from 16: 1 direction -0.044, +0.022, -0.059, +0.046 over the four scenes; 2: -0.051, +0.008,
//!      -0.017, +0.020; 4: -0.014, +0.002, -0.005, +0.007; 8: -0.003, +0.0005, -0.001, +0.002. The mirror part
//!      of the beam is 0.0502 whatever the paint.
//!   4  Cost, plain matrices on one thread: a slab by doubling 33 us with one direction, 99 with four, 385 with
//!      eight (27 to 32 doublings); one product 1.2, 2.9 and 10 us.
//! READING: one object and one product serve the surface, the paint and the ground, with a beam and any number of
//!   diffuse directions, and the laws hold to rounding. Two fluxes are right for a thick white (the Python's
//!   coefficients are tuned for it: 0.0003) and wrong by 0.03 to 0.07 of reflectance for a coloured body, a
//!   glaze or a thin wash, which is most of a painting: several steps of visible lightness. Four directions are
//!   within 0.001 to 0.004 under even light and 0.002 to 0.014 toward a camera; eight within 0.003 everywhere.
//!   Doubling is far too slow to make a slab in every cell and band (a megapixel of 18 bands at four directions
//!   would take half an hour): a slab must come from its modes in closed form (each mode is a Kubelka-Munk-like
//!   pair of exponentials; the modes depend on omega and g alone, not on thickness) or from a table over
//!   (thickness, omega, g). The product must be fixed-size arithmetic in lanes, not these allocated matrices.
//! NOT SHOWN: the slab from its modes, and its cost; relief (a tilted surface); a rough surface; gain and any
//!   source; the absorbed power in each layer (the ledger), which needs the fluxes inside the stack; a real
//!   pigment's phase function (Mie's, not Henyey and Greenstein's); polarisation; the Python engine itself run
//!   on these scenes.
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

/// What a scene reads: under even light, the reflectance; under the beam, the whole reflectance, the mirror part,
/// and the radiance toward the stream nearest the normal over a perfect matte white's.
fn readings(n: usize, index: f64, tau: f64, omega: f64, g: f64, rho: f64) -> [f64; 4] {
    let (mu, w) = directions(n);
    let (top, mu_in) = surface(n, index, std::f64::consts::FRAC_1_SQRT_2);
    let (paint, _) = slab(n, tau, omega, g, mu_in);
    let whole = star(&top, &star(&paint, &ground(n, rho)));
    let even: f64 = (0..n).map(|j| 2.0 * w[j] * mu[j] * (0..=n).map(|i| whole.r.at(i, j)).sum::<f64>()).sum();
    let beam: f64 = (0..=n).map(|i| whole.r.at(i, n)).sum();
    let toward = whole.r.at(n - 1, n) / (2.0 * w[n - 1] * mu[n - 1]);
    [even, beam, whole.r.at(n, n), toward]
}

fn main() {
    // 1. one diffuse direction is Kubelka and Munk's slab
    println!("1  one diffuse direction against Kubelka and Munk's closed form (K = 2 (1 - omega) tau, S = omega tau (1 - 3 g' / 4), per thickness, after delta-M)");
    let mut worst = 0.0f64;
    for (tau, omega, g) in [(200.0, 0.99995, 0.55), (60.0, 0.80, 0.70), (0.5, 0.30, 0.80), (3.0, 0.9999, 0.55), (0.01, 0.5, 0.0), (20.0, 1.0, 0.3)] {
        let (l, doublings) = slab(1, tau, omega, g, 0.7);
        let f = g * g;
        let (t1, o1, g1) = ((1.0 - omega * f) * tau, (1.0 - f) * omega / (1.0 - omega * f), (g - f) / (1.0 - f));
        let (k, s) = (2.0 * (1.0 - o1) * t1, o1 * t1 * (1.0 - 0.75 * g1));
        let x = (k * (k + 2.0 * s)).sqrt();
        let u = if x > 1e-6 { x.tanh() / x } else { 1.0 - x * x / 3.0 };
        let den = 1.0 + (k + s) * u;
        let (r, t) = (s * u / den, 1.0 / (x.cosh() * den));
        let far = (l.r.at(0, 0) - r).abs().max((l.t.at(0, 0) - t).abs());
        worst = worst.max(far);
        println!("   tau {tau:7}, omega {omega:7}, g {g:4}: R {:.9} against {r:.9}, T {:.3e} against {t:.3e}; {doublings} doublings", l.r.at(0, 0), l.t.at(0, 0));
    }
    println!("   farthest: {worst:.1e}");

    // 2. the product is a lawful monoid and loses no power
    println!("2  the product: associative, with an identity, and never yielding more than arrives");
    for n in [1, 2, 4, 8] {
        let (top, mu_in) = surface(n, 1.5, std::f64::consts::FRAC_1_SQRT_2);
        let (a, _) = slab(n, 0.5, 0.30, 0.80, mu_in);
        let (b, _) = slab(n, 60.0, 0.80, 0.70, mu_in);
        let c = ground(n, 0.8);
        let (left, right) = (star(&star(&top, &a), &star(&b, &c)), star(&top, &star(&a, &star(&b, &c))));
        let apart = left.r.farthest(&right.r).max(left.t.farthest(&right.t)).max(left.rp.farthest(&right.rp)).max(left.tp.farthest(&right.tp));
        let nothing = Layer { r: M::zero(n + 1), t: M::one(n + 1), rp: M::zero(n + 1), tp: M::one(n + 1) };
        let same = star(&nothing, &b).r.farthest(&b.r).max(star(&b, &nothing).t.farthest(&b.t));
        let order = star(&a, &b).r.farthest(&star(&b, &a).r);
        println!(
            "   {n} directions: two bracketings {apart:.1e} apart; the empty layer changes a slab by {same:.1e}; glaze over body against body over glaze {order:.2}; power gained at most: surface {:.1e}, slabs {:.1e} and {:.1e}, the whole {:.1e}",
            gained(&top), gained(&a), gained(&b), gained(&left)
        );
    }

    // 3. what more directions change in what is read, and 4. what they cost
    println!("3  a surface of index 1.5 over a slab over a matte ground; read with 1, 2, 4, 8 diffuse directions, as the difference from 16");
    let scenes = [("a thick white", 200.0, 0.99995, 0.55, 0.5), ("a red earth", 60.0, 0.80, 0.70, 0.8), ("a thin glaze", 0.5, 0.30, 0.80, 0.85), ("a thin white wash over dark", 3.0, 0.9999, 0.55, 0.1)];
    for (name, tau, omega, g, rho) in scenes {
        let truth = readings(16, 1.5, tau, omega, g, rho);
        println!("   {name}: with 16 directions, under even light {:.4}; under the beam {:.4} in all, {:.4} of it mirrored, and toward the camera {:.4} of a matte white", truth[0], truth[1], truth[2], truth[3]);
        // the two-flux model as goo's Python engine has it: K = 2 mu_a, S = 3/4 mu_s (1 - g), Kubelka and Munk's slab,
        // the surface by its reflectance of even light from each side (Saunderson)
        let (k, sc) = (2.0 * (1.0 - omega) * tau, 0.75 * omega * tau * (1.0 - g));
        let x = (k * (k + 2.0 * sc)).sqrt();
        let u = if x > 1e-6 { x.tanh() / x } else { 1.0 - x * x / 3.0 };
        let den = 1.0 + (k + sc) * u;
        let (rs, ts) = (sc * u / den, 1.0 / (x.cosh() * den));
        let body = rs + ts * ts * rho / (1.0 - rs * rho);
        let (top, _) = surface(1, 1.5, std::f64::consts::FRAC_1_SQRT_2);
        let (re, ri) = (top.r.at(0, 0), top.rp.at(0, 0));
        let python = re + (1.0 - re) * (1.0 - ri) * body / (1.0 - ri * body);
        println!("      the Python's two fluxes: even light {:+.4} (its pictures read this less the mirror part)", python - truth[0]);
        for n in [1, 2, 4, 8] {
            let r = readings(n, 1.5, tau, omega, g, rho);
            println!("      {n} direction(s): even light {:+.4}, the beam in all {:+.4}, toward the camera {:+.4}", r[0] - truth[0], r[1] - truth[1], r[3] - truth[3]);
        }
    }
    println!("4  the cost of one slab (tau 60) and of one product, in microseconds, one thread, plain matrices");
    for n in [1, 2, 4, 8, 16] {
        let t = Instant::now();
        let reps = if n <= 2 { 2000 } else { 200 };
        let mut doublings = 0;
        let mut keep = 0.0;
        for k in 0..reps {
            let (l, d) = slab(n, 60.0 + k as f64 * 1e-6, 0.80, 0.70, 0.85);
            doublings = d;
            keep += l.r.at(0, 0);
        }
        let slab_us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
        let (a, _) = slab(n, 60.0, 0.80, 0.70, 0.85);
        let t = Instant::now();
        for _ in 0..reps * 10 {
            keep += star(&a, &a).r.at(0, 0);
        }
        let star_us = t.elapsed().as_secs_f64() * 1e6 / (reps * 10) as f64;
        println!("   {n:2} direction(s): a slab {slab_us:9.2} ({doublings} doublings), a product {star_us:7.3}    [{keep:.3}]");
    }
}
