//! Measures the law's forms against each other, for each kind of number they can be compiled for.
//! Forms: by hand, exact (dual numbers through the definition), written (the kernels), and the written curvature.
//! Prints build-service lines (name, cells, threads, ns per cell, digest) to stdout and a table to stderr.
use goo_law::dual::DN;
use goo_law::kernels as k;
use goo_law::mixing::{potentials_by_hand, stored};
use goo_law::real::{Lanes, Pack, Real};
use std::hint::black_box;
use std::time::Instant;

/// Cell evaluations per timing: a megapixel's worth, done on a block that stays in cache or on the whole panel.
const WORK: usize = 1024 * 768;

struct Scene<const P: usize> {
    q: [Vec<f64>; P],
    v: [Vec<f64>; P],
    kt: f64,
    c: [f64; P],
    b: [[f64; P]; P],
}

fn scene<const P: usize>(n: usize) -> Scene<P> {
    let u = |a: usize, b: usize, k: f64| (((a * 31 + b * 17 + 1) as f64) * k).fract();
    Scene {
        q: std::array::from_fn(|i| {
            (0..n)
                .map(|n| 30e-6 / P as f64 * (0.2 + u(n, i, 0.618_033_988_749_895)))
                .collect()
        }),
        v: std::array::from_fn(|i| (0..n).map(|n| 1e-9 * (0.5 - u(n, i, 0.732_050_807_568_877))).collect()),
        kt: 4.05e-21,
        c: std::array::from_fn(|i| [3.3e28, 1.0e25, 5.0e27, 2.0e27][i % 4]),
        b: std::array::from_fn(|i| {
            std::array::from_fn(|j| if i == j { 0.0 } else { 1.0e7 * (1 + (i + j) % 7) as f64 })
        }),
    }
}

fn digest<const P: usize>(p: &[Vec<f64>; P]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for x in p.iter().flatten() {
        for b in x.to_bits().to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// The four forms, each a function of a cell's amounts and a direction, for any kind of number.
#[derive(Copy, Clone, PartialEq)]
enum Form {
    Hand,
    Exact,
    Written,
    Curvature,
}

macro_rules! forms {
    ($name:ident, $p:literal, $written:path, $curv:path) => {
        #[inline(always)]
        fn $name<R: Real>(form: Form, q: &[R; $p], v: &[R; $p], s: &Scene<$p>) -> [R; $p] {
            let (kt, c, b) = (R::c(s.kt), s.c.map(R::c), s.b.map(|r| r.map(R::c)));
            match form {
                Form::Hand => potentials_by_hand(q, kt, &c, &b),
                Form::Exact => {
                    stored(
                        &DN::inputs(q),
                        DN::c(s.kt),
                        &s.c.map(DN::c),
                        &s.b.map(|r| r.map(DN::c)),
                    )
                    .1
                }
                Form::Written => $written(q, kt, &c, &b).1,
                Form::Curvature => $curv(q, v, kt, &c, &b),
            }
        }
    };
}
forms!(forms3, 3, k::mixing_3, k::mixing_curvature_3);
forms!(forms8, 8, k::mixing_8, k::mixing_curvature_8);

/// ns per cell and the digest of the output, for one form with one kind of number.
fn time<V: Pack, const P: usize>(
    s: &Scene<P>,
    form: Form,
    f: impl Fn(Form, &[V; P], &[V; P], &Scene<P>) -> [V; P],
) -> (f64, u64) {
    let n = s.q[0].len();
    let mut out: [Vec<f64>; P] = std::array::from_fn(|_| vec![0.0; n]);
    let mut best = f64::INFINITY;
    for _ in 0..15 {
        let t = Instant::now();
        for _ in 0..WORK / n {
            let (q, v) = (black_box(&s.q), black_box(&s.v));
            for at in (0..n).step_by(V::CELLS) {
                let ql: [V; P] = std::array::from_fn(|i| V::load(&q[i][at..]));
                let vl: [V; P] = if form == Form::Curvature {
                    std::array::from_fn(|i| V::load(&v[i][at..]))
                } else {
                    ql
                };
                let r = f(form, &ql, &vl, s);
                for i in 0..P {
                    r[i].store(&mut out[i][at..]);
                }
            }
            black_box(&out);
        }
        best = best.min(t.elapsed().as_secs_f64());
    }
    (best / WORK as f64 * 1e9, digest(&out))
}

macro_rules! table {
    ($p:literal, $n:expr, $forms:ident) => {{
        let s = scene::<$p>($n);
        let place = if $n < WORK { "block" } else { "panel" };
        eprintln!("\n{} substances present, {} cells at a time; ns per cell", $p, $n);
        eprintln!(
            "  {:10} {:>9} {:>9} {:>9} {:>9}   same bits in every column",
            "", "one cell", "array x4", "array x16", "AVX2 x4"
        );
        for (form, name) in [
            (Form::Hand, "hand"),
            (Form::Exact, "exact"),
            (Form::Written, "written"),
            (Form::Curvature, "curvature"),
        ] {
            let a = time::<f64, $p>(&s, form, $forms);
            let b = time::<Lanes<4>, $p>(&s, form, $forms);
            let c = time::<Lanes<16>, $p>(&s, form, $forms);
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            let d = time::<goo_law::real::avx2::F4, $p>(&s, form, $forms);
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
            let d = (f64::NAN, a.1);
            eprintln!(
                "  {name:10} {:9.2} {:9.2} {:9.2} {:9.2}   {}",
                a.0,
                b.0,
                c.0,
                d.0,
                a.1 == b.1 && a.1 == c.1 && a.1 == d.1
            );
            let fastest = b.0.min(c.0).min(if d.0.is_nan() { f64::INFINITY } else { d.0 });
            println!("{name}-{}-{place}\t{}\t1\t{fastest:.3}\t{:016x}", $p, $n, a.1);
        }
    }};
}

fn main() {
    table!(3, 1024, forms3);
    table!(8, 1024, forms8);
    table!(3, WORK, forms3);
}
