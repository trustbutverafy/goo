//! What this crate promises, as tests.

use crate::dual::{D1, DN};
use crate::kernels as k;
use crate::mixing::{potentials_by_hand, stored};
use crate::real::{Lanes, Pack, Real};

/// A fixed, irregular number in [0, 1): no generator to depend on.
fn u(a: usize, b: usize) -> f64 {
    (((a * 31 + b * 17 + 1) as f64) * 0.618_033_988_749_895).fract()
}

struct Case<const P: usize> {
    q: [f64; P],
    v: [f64; P],
    kt: f64,
    c: [f64; P],
    b: [[f64; P]; P],
}

/// Cell `n` of a test scene: amounts over six orders of magnitude, real-sized constants, a symmetric interaction.
fn case<const P: usize>(n: usize) -> Case<P> {
    Case {
        q: std::array::from_fn(|i| 30e-6 * 10f64.powf(-6.0 * u(n, i))),
        v: std::array::from_fn(|i| 1e-9 * (0.5 - u(n + 3, i))),
        kt: 4.05e-21,
        c: std::array::from_fn(|i| [3.3e28, 1.0e25, 5.0e27, 2.0e27][i % 4]),
        b: std::array::from_fn(|i| {
            std::array::from_fn(|j| if i == j { 0.0 } else { 1.0e7 * (1 + (i + j) % 7) as f64 })
        }),
    }
}

fn close(got: f64, want: f64, scale: f64, tol: f64, what: &str) {
    assert!(
        (got - want).abs() <= tol * scale.max(want.abs()),
        "{what}: got {got:e}, want {want:e}"
    );
}

/// Runs the body once for each number of present substances that kernels are written for.
macro_rules! for_each_present {
    ($p:ident, $written:ident, $curvature:ident, $body:block) => {{
        macro_rules! one {
            ($n:literal, $w:path, $c:path) => {{
                const $p: usize = $n;
                #[allow(unused_imports)]
                use {$c as $curvature, $w as $written};
                $body
            }};
        }
        one!(1, k::mixing_1, k::mixing_curvature_1);
        one!(2, k::mixing_2, k::mixing_curvature_2);
        one!(3, k::mixing_3, k::mixing_curvature_3);
        one!(4, k::mixing_4, k::mixing_curvature_4);
        one!(6, k::mixing_6, k::mixing_curvature_6);
        one!(8, k::mixing_8, k::mixing_curvature_8);
    }};
}

#[test]
fn the_kernels_are_what_the_law_writes() {
    assert!(
        crate::write::kernels() == include_str!("kernels.rs"),
        "src/kernels.rs is stale: cargo run -p goo-law --bin goo-law-write"
    );
}

#[test]
fn written_energy_and_potentials_are_the_exact_ones_to_rounding() {
    for_each_present!(P, written, curvature, {
        for n in 0..200 {
            let s = case::<P>(n);
            let exact = stored(
                &DN::inputs(&s.q),
                DN::c(s.kt),
                &s.c.map(DN::c),
                &s.b.map(|r| r.map(DN::c)),
            );
            let (f, mu) = written(&s.q, s.kt, &s.c, &s.b);
            // a potential is a difference of terms of size kT c (alone in a cell it is exactly 0, and every form
            // leaves rounding of that size), so its error is measured against the terms as well as the result
            let terms = s.c.iter().fold(0.0f64, |m, c| m.max(s.kt * c));
            let scale = exact.1.iter().fold(terms, |m, x| m.max(x.abs()));
            // ln(q / h) is ill-conditioned where a substance is nearly alone (q / h near 1): one unit in the last
            // place of its argument is that much of kT c q in the energy, whatever the size of the logarithm. So
            // the error is measured against kT c q and the pair terms, not against the energy.
            let h: f64 = s.q.iter().sum();
            let sizes: f64 = (0..P)
                .map(|i| {
                    s.kt * s.c[i] * s.q[i]
                        + (0..P)
                            .map(|j| (0.5 * s.b[i][j] * s.q[i] * s.q[j] / h).abs())
                            .sum::<f64>()
                })
                .sum();
            close(f, exact.0, sizes, 2e-15, "energy");
            for i in 0..P {
                close(mu[i], exact.1[i], scale, 1e-12, "potential");
            }
            let hand = potentials_by_hand(&s.q, s.kt, &s.c, &s.b);
            for i in 0..P {
                close(hand[i], exact.1[i], scale, 1e-12, "hand-written potential");
            }
        }
    });
}

#[test]
fn written_curvature_is_the_exact_one_to_rounding() {
    for_each_present!(P, written, curvature, {
        for n in 0..200 {
            let s = case::<P>(n);
            // exact: the gradient's derivative along v, by dual numbers inside dual numbers
            let x: [DN<D1<f64>, P>; P] = std::array::from_fn(|i| {
                DN(
                    D1(s.q[i], s.v[i]),
                    std::array::from_fn(|j| D1(if i == j { 1.0 } else { 0.0 }, 0.0)),
                )
            });
            let exact = stored(&x, DN::c(s.kt), &s.c.map(DN::c), &s.b.map(|r| r.map(DN::c)))
                .1
                .map(|d| d.1);
            let got = curvature(&s.q, &s.v, s.kt, &s.c, &s.b);
            // the terms of a curvature cancel, so its error is measured against the largest term, not the result
            let scale = (0..P)
                .map(|i| (s.kt * s.c[i] / s.q[i] * s.v[i]).abs())
                .fold(0.0f64, f64::max);
            for i in 0..P {
                close(got[i], exact[i], scale, 1e-12, "curvature");
            }
        }
    });
}

/// The written kernels, run over a block with one kind of number: every output bit.
fn bits<V: Pack, const P: usize>(f: impl Fn(&[V; P], &[V; P], V, &[V; P], &[[V; P]; P]) -> Vec<V>) -> Vec<u64> {
    const N: usize = 64;
    let s: Vec<Case<P>> = (0..N).map(case::<P>).collect();
    let mut out = Vec::new();
    for at in (0..N).step_by(V::CELLS) {
        let col = |g: &dyn Fn(&Case<P>) -> f64| V::load(&s[at..at + V::CELLS].iter().map(g).collect::<Vec<_>>());
        let q: [V; P] = std::array::from_fn(|i| col(&|c| c.q[i]));
        let v: [V; P] = std::array::from_fn(|i| col(&|c| c.v[i]));
        for r in f(&q, &v, V::c(s[0].kt), &s[0].c.map(V::c), &s[0].b.map(|r| r.map(V::c))) {
            let mut cells = vec![0.0; V::CELLS];
            r.store(&mut cells);
            out.extend(cells.iter().map(|x| x.to_bits()));
        }
    }
    // cell order: regroup lane-major output into (output, cell) order independent of the lane count
    let per = out.len() / N;
    let mut sorted = vec![0u64; out.len()];
    for (i, b) in out.iter().enumerate() {
        let (group, rest) = (i / (per * V::CELLS), i % (per * V::CELLS));
        let (which, lane) = (rest / V::CELLS, rest % V::CELLS);
        sorted[which * N + group * V::CELLS + lane] = *b;
    }
    sorted
}

#[test]
fn every_kind_of_number_gives_the_same_bits() {
    for_each_present!(P, written, curvature, {
        fn all<V: Pack, const P: usize>(
            w: impl Fn(&[V; P], V, &[V; P], &[[V; P]; P]) -> (V, [V; P]),
            c: impl Fn(&[V; P], &[V; P], V, &[V; P], &[[V; P]; P]) -> [V; P],
        ) -> Vec<u64> {
            bits::<V, P>(|q, v, kt, cc, b| {
                let (f, mu) = w(q, kt, cc, b);
                std::iter::once(f).chain(mu).chain(c(q, v, kt, cc, b)).collect()
            })
        }
        let one = all::<f64, P>(written, curvature);
        assert!(one == all::<Lanes<4>, P>(written, curvature), "arrays of 4");
        assert!(one == all::<Lanes<16>, P>(written, curvature), "arrays of 16");
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        assert!(one == all::<crate::real::avx2::F4, P>(written, curvature), "AVX2");
    });
}

#[test]
fn our_logarithm_is_within_one_place_of_the_systems() {
    let mut worst = 0u64;
    for n in 0..200_000 {
        let x = 10f64.powf(-300.0 + 600.0 * u(n, 7));
        let (ours, theirs) = (crate::real::ln(x), x.ln());
        worst = worst.max(ours.to_bits().abs_diff(theirs.to_bits()));
    }
    assert!(worst <= 1, "{worst} units in the last place");
}

#[test]
fn a_product_divided_by_its_own_factor_loses_it() {
    use crate::sym::{emit, gradient, Sym};
    Sym::reset();
    let (kt, c, q, h) = (Sym::var(0), Sym::var(1), Sym::var(2), Sym::var(3));
    assert_eq!((kt * (c * q)) / q, kt * c);
    // d/dq of c q ln(q / h) is c ln(q / h) + c, with no division left in it
    let d = gradient(c * q * (q / h).ln(), &[q]);
    let (body, count) = emit(&d, &|i| format!("x{i}"), "{0}");
    assert_eq!((count.div, count.ln), (1, 1), "{body}");
}

/// The Python engine's own numbers for four real liquids (water, ethanol, gum arabic, linseed oil), written by a
/// script into `out/law/python_mixing.txt`. Skipped where that file is absent: the Python is a measuring stick
/// while it exists, not a dependency.
#[test]
fn the_law_gives_the_python_engines_values_for_real_liquids() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../out/law/python_mixing.txt");
    let Ok(text) = std::fs::read_to_string(path) else {
        eprintln!("skipped: no {path}");
        return;
    };
    let rows: Vec<Vec<f64>> = text
        .lines()
        .map(|l| l.split_whitespace().map(|x| x.parse().unwrap()).collect())
        .collect();
    const P: usize = 4;
    assert_eq!(rows[0][0] as usize, P);
    let (n, kt) = (rows[0][1] as usize, rows[0][2]);
    let c: [f64; P] = rows[1][..].try_into().unwrap();
    let b: [[f64; P]; P] = std::array::from_fn(|i| rows[2 + i][..].try_into().unwrap());
    let (mut worst_f, mut worst_mu) = (0.0f64, 0.0f64);
    for row in &rows[2 + P..2 + P + n] {
        let q: [f64; P] = row[..P].try_into().unwrap();
        let (f, mu) = k::mixing_4(&q, kt, &c, &b);
        let scale = row[P + 1..].iter().fold(0.0f64, |m, x| m.max(x.abs()));
        // against the sizes of the energy's terms, which cancel (the energy passes through zero as compositions vary)
        let h: f64 = q.iter().sum();
        let sizes: f64 = (0..P)
            .map(|i| kt * c[i] * q[i] + (0..P).map(|j| (0.5 * b[i][j] * q[i] * q[j] / h).abs()).sum::<f64>())
            .sum();
        worst_f = worst_f.max((f - row[P]).abs() / sizes);
        for i in 0..P {
            worst_mu = worst_mu.max((mu[i] - row[P + 1 + i]).abs() / scale);
        }
    }
    eprintln!("against the Python engine, {n} cells of 4 real liquids: energy {worst_f:.1e}, potentials {worst_mu:.1e} (relative)");
    // The potentials agree to rounding. The energy is held to 1e-11: the Python's own two implementations (numpy
    // and numba) differ from each other by 3.5e-12 in it, so it measures no finer than that.
    assert!(worst_f < 1e-11 && worst_mu < 1e-13);
}

#[test]
fn the_logarithm_of_a_share_keeps_its_digits() {
    // A substance with a trace e of something else: its share is 1 / (1 + e), whose logarithm is -ln(1 + e),
    // known here from its series to every digit.
    let (mut plain_worst, mut share_worst) = (0.0f64, 0.0f64);
    for k in 3..=12 {
        let e = 10f64.powi(-k) * 1.37;
        let truth = -(1..=9)
            .rev()
            .fold(0.0, |sum, n| e * (if n % 2 == 1 { 1.0 } else { -1.0 } / n as f64 + sum));
        let (q, rest) = (25e-6, 25e-6 * e);
        let h = q + rest;
        let plain = crate::real::ln(q / h);
        let share = crate::real::ln_share(q, rest, 1.0 / h);
        plain_worst = plain_worst.max(((plain - truth) / truth).abs() * e);
        share_worst = share_worst.max(((share - truth) / truth).abs());
        assert!(
            ((share - truth) / truth).abs() < 1e-15,
            "trace {e:e}: {share:e} against {truth:e}"
        );
    }
    // the plain form's relative error is about one unit in the last place divided by the trace
    eprintln!(
        "ln of a share near 1: plain form loses to {plain_worst:.1e} / trace; ln_share is within {share_worst:.1e}"
    );
    assert!(plain_worst > 1e-17);
    // and for a small share the two are the same number
    assert_eq!(
        crate::real::ln_share(1e-9, 1.0, 1.0 / (1.0 + 1e-9)),
        crate::real::ln(1e-9 * (1.0 / (1.0 + 1e-9)))
    );
}

#[test]
fn a_law_that_changes_form_writes_a_correct_kernel() {
    use crate::crowding::stored;
    let (phim, xe) = (0.64, 0.58);
    let mut all: Vec<(f64, f64, f64, f64)> = Vec::new();
    for n in 0..400 {
        let x = 0.001 + 0.75 * u(n, 11); // on both sides of the entry point, and past the packing limit
                                         // exact: value and slope by one dual, curvature by a dual inside it
        let e = stored(DN::<D1<f64>, 1>(D1(x, 1.0), [D1(1.0, 0.0)]), DN::c(phim), DN::c(xe));
        let (f, d, dd) = k::crowding(x, phim, xe);
        assert!(
            f.is_finite() && d.is_finite() && dd.is_finite(),
            "x = {x}: {f} {d} {dd}"
        );
        close(f, e.0 .0, 1.0, 1e-13, "crowding energy");
        close(d, e.1[0].0, 1.0, 1e-12, "crowding slope");
        close(dd, e.1[0].1, 1.0, 1e-11, "crowding curvature");
        if x > xe {
            assert_eq!(dd, 0.0, "past the entry point the energy is a straight line");
        }
        all.push((x, f, d, dd));
    }
    // energy and slope are continuous across the entry point
    let step = 1e-9;
    let (below, above) = (k::crowding(xe - step, phim, xe), k::crowding(xe + step, phim, xe));
    assert!((above.0 - below.0).abs() < 1e-6 && (above.1 - below.1).abs() < 1e-5);
    // and four cells at a time, each on its own side, give the bits of one at a time
    for group in all.chunks(4) {
        let x = Lanes::<4>(std::array::from_fn(|i| group[i].0));
        let (f, d, dd) = k::crowding(x, Lanes::c(phim), Lanes::c(xe));
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        let wide = {
            use crate::real::avx2::F4;
            let r = k::crowding(F4::load(&x.0), F4::c(phim), F4::c(xe));
            let mut o = [[0.0; 4]; 3];
            (r.0.store(&mut o[0]), r.1.store(&mut o[1]), r.2.store(&mut o[2]));
            o
        };
        #[allow(clippy::needless_range_loop)] // i indexes four things side by side
        for i in 0..4 {
            assert_eq!(
                (f.0[i].to_bits(), d.0[i].to_bits(), dd.0[i].to_bits()),
                (group[i].1.to_bits(), group[i].2.to_bits(), group[i].3.to_bits())
            );
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            assert_eq!(
                (wide[0][i].to_bits(), wide[1][i].to_bits(), wide[2][i].to_bits()),
                (group[i].1.to_bits(), group[i].2.to_bits(), group[i].3.to_bits())
            );
        }
    }
}

/// The Python engine's numbers for a real paste, from `compare/paste_python.py`: parameters, then cells.
struct PythonPaste<const NL: usize, const NP: usize> {
    kt: f64,
    cl: [f64; NL],
    b: [[f64; NL]; NL],
    cp: [f64; NP],
    phim: [f64; NP],
    xe: [f64; NP],
    a: [f64; NP],
    pie: [f64; NP],
    cells: Vec<Vec<f64>>,
}

fn python_paste<const NL: usize, const NP: usize>() -> Option<PythonPaste<NL, NP>> {
    let path = format!(
        "{}/../../out/law/python_paste_{NL}_{NP}.txt",
        env!("CARGO_MANIFEST_DIR")
    );
    let text = std::fs::read_to_string(&path)
        .map_err(|_| eprintln!("skipped: no {path}"))
        .ok()?;
    let rows: Vec<Vec<f64>> = text
        .lines()
        .map(|l| l.split_whitespace().map(|x| x.parse().unwrap()).collect())
        .collect();
    let arr = |r: usize| -> [f64; NP] { rows[r][..].try_into().unwrap() };
    Some(PythonPaste {
        kt: rows[0][3],
        cl: rows[1][..].try_into().unwrap(),
        b: std::array::from_fn(|i| rows[2 + i][..].try_into().unwrap()),
        cp: arr(2 + NL),
        phim: arr(3 + NL),
        xe: arr(4 + NL),
        a: arr(5 + NL),
        pie: arr(6 + NL),
        cells: rows[7 + NL..].to_vec(),
    })
}

macro_rules! paste_tests {
    ($name:ident, $nl:literal, $np:literal, $kernel:path, $curvature:path) => {
        #[test]
        fn $name() {
            const NL: usize = $nl;
            const NP: usize = $np;
            let Some(py) = python_paste::<NL, NP>() else { return };
            let (mut worst_f, mut worst_mu, mut worst_exact, mut worst_curv, mut past) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0);
            for (n, row) in py.cells.iter().enumerate() {
                let ql: [f64; NL] = row[..NL].try_into().unwrap();
                let qp: [f64; NP] = row[NL..NL + NP].try_into().unwrap();
                let liquid: f64 = ql.iter().sum();
                past += (0..NP).filter(|&p| qp[p] / (qp[p] + liquid) > py.xe[p]).count();
                let (f, ml, mp) = $kernel(&ql, &qp, py.kt, &py.cl, &py.b, &py.cp, &py.phim, &py.xe, &py.a, &py.pie);
                let got: Vec<f64> = ml.iter().chain(mp.iter()).copied().collect();
                let want = &row[NL + NP + 1..];
                // sizes of what cancels: the entropy terms, the pair terms, and the crowding's linear term
                let sizes: f64 = (0..NL).map(|i| py.kt * py.cl[i] * ql[i]).sum::<f64>()
                    + (0..NL).map(|i| (0..NL).map(|j| (0.5 * py.b[i][j] * ql[i] * ql[j] / liquid).abs()).sum::<f64>()).sum::<f64>()
                    + (0..NP).map(|p| (py.a[p] * qp[p]).abs() + py.pie[p] * liquid).sum::<f64>();
                let scale = want.iter().fold(0.0f64, |m, x| m.max(x.abs()));
                worst_f = worst_f.max((f - row[NL + NP]).abs() / sizes);
                for i in 0..NL + NP {
                    assert!(got[i].is_finite(), "cell {n}: potential {i} is {}", got[i]);
                    worst_mu = worst_mu.max((got[i] - want[i]).abs() / scale);
                }
                // and against the exact derivatives of the definition, by dual numbers
                type D = DN<f64, { $nl + $np }>;
                let seed = |i: usize, x: f64| D { 0: x, 1: std::array::from_fn(|j| if i == j { 1.0 } else { 0.0 }) };
                let c = |x: f64| D::c(x);
                let exact = crate::paste::stored(
                    &std::array::from_fn::<D, NL, _>(|i| seed(i, ql[i])),
                    &std::array::from_fn::<D, NP, _>(|p| seed(NL + p, qp[p])),
                    c(py.kt), &py.cl.map(c), &py.b.map(|r| r.map(c)), &py.cp.map(c), &py.phim.map(c), &py.xe.map(c), &py.a.map(c), &py.pie.map(c),
                );
                for i in 0..NL + NP {
                    worst_exact = worst_exact.max((got[i] - exact.1[i]).abs() / scale);
                }
                // the curvature kernel against a difference of the potentials
                let (vl, vp): ([f64; NL], [f64; NP]) = (std::array::from_fn(|i| ql[i] * 0.3 * (0.5 - u(n, i))), std::array::from_fn(|p| qp[p] * 0.3 * (0.5 - u(n, 9 + p))));
                let (hl, hp) = $curvature(&ql, &qp, &vl, &vp, py.kt, &py.cl, &py.b, &py.cp, &py.phim, &py.xe, &py.a, &py.pie);
                let e = 1e-5;
                let at = |s: f64| {
                    let (a, b): ([f64; NL], [f64; NP]) = (std::array::from_fn(|i| ql[i] + s * vl[i]), std::array::from_fn(|p| qp[p] + s * vp[p]));
                    let (_, ml, mp) = $kernel(&a, &b, py.kt, &py.cl, &py.b, &py.cp, &py.phim, &py.xe, &py.a, &py.pie);
                    ml.iter().chain(mp.iter()).copied().collect::<Vec<f64>>()
                };
                let (plus, minus) = (at(e), at(-e));
                let hv: Vec<f64> = hl.iter().chain(hp.iter()).copied().collect();
                let big = hv.iter().fold(0.0f64, |m, x| m.max(x.abs()));
                // a cell whose step crosses the entry point has a kink between the two samples; leave those out
                let crosses = (0..NP).any(|p| {
                    let x = |s: f64| (qp[p] + s * vp[p]) / (qp[p] + s * vp[p] + (0..NL).map(|i| ql[i] + s * vl[i]).sum::<f64>());
                    (x(e) > py.xe[p]) != (x(-e) > py.xe[p])
                });
                if !crosses {
                    for i in 0..NL + NP {
                        worst_curv = worst_curv.max(((plus[i] - minus[i]) / (2.0 * e) - hv[i]).abs() / big);
                    }
                }
            }
            eprintln!("paste of {NL} liquids and {NP} populations, {} cells ({past} past the entry point): energy against Python {worst_f:.1e}, potentials against Python {worst_mu:.1e}, against exact {worst_exact:.1e}, curvature against a difference {worst_curv:.1e}", py.cells.len());
            assert!(worst_f < 1e-11 && worst_mu < 1e-11 && worst_exact < 1e-12 && worst_curv < 1e-6);
        }
    };
}
paste_tests!(
    the_whole_mixing_law_gives_the_python_engines_values_for_a_rutile_paste,
    2,
    1,
    k::paste_2_1,
    k::paste_curvature_2_1
);
paste_tests!(
    the_whole_mixing_law_gives_the_python_engines_values_for_two_pigments,
    2,
    2,
    k::paste_2_2,
    k::paste_curvature_2_2
);

#[test]
fn our_exponential_is_within_one_place_of_the_systems_and_the_same_in_lanes() {
    let (mut worst, mut xs) = (0u64, Vec::new());
    for n in 0..200_000 {
        let x = -700.0 + 1400.0 * u(n, 13);
        worst = worst.max(crate::real::exp(x).to_bits().abs_diff(x.exp().to_bits()));
        xs.push(x);
    }
    assert!(worst <= 1, "{worst} units in the last place");
    assert_eq!(crate::real::exp(0.0), 1.0);
    for group in xs.chunks(4).take(5000) {
        let want: [u64; 4] = std::array::from_fn(|i| crate::real::exp(group[i]).to_bits());
        assert_eq!(Lanes::<4>::load(group).exp().0.map(f64::to_bits), want);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            let mut got = [0.0; 4];
            Real::exp(crate::real::avx2::F4::load(group)).store(&mut got);
            assert_eq!(got.map(f64::to_bits), want);
        }
    }
}

#[test]
fn a_potential_is_kt_c_ln_share_plus_a_rest_that_is_finite_where_the_substance_is_absent() {
    for n in 0..200 {
        let s = case::<3>(n);
        let total: f64 = s.q.iter().sum();
        let (_, mu) = k::mixing_3(&s.q, s.kt, &s.c, &s.b);
        let rest = k::mixing_rest_3(&s.q, s.kt, &s.c, &s.b);
        let scale = s.c.iter().fold(0.0f64, |m, c| m.max(s.kt * c));
        for i in 0..3 {
            close(
                s.kt * s.c[i] * (s.q[i] / total).ln() + rest[i],
                mu[i],
                scale,
                1e-12,
                "share and rest",
            );
        }
        // strike one substance out of the cell: its rest is still a number, and so are the others'
        let mut q = s.q;
        q[n % 3] = 0.0;
        let rest = k::mixing_rest_3(&q, s.kt, &s.c, &s.b);
        assert!(rest.iter().all(|r| r.is_finite()), "{rest:?}");
    }
}

#[test]
fn the_particles_kernel_gives_the_exact_exchange_potential_and_is_finite_where_a_population_is_absent() {
    // a 0.3 um sphere (kT c = 0.2865 Pa) and a finer one, in a liquid; shares from a trace to past the entry point
    let (kt, cp, phim, xe, a, pie) = (
        4.05e-21,
        [7.07e19, 5.6e20],
        [0.64, 0.60],
        [0.58, 0.55],
        [0.3, 0.1],
        [2.0e3, 9.0e3],
    );
    for n in 0..300 {
        let liquid = 20e-6 * (0.2 + u(n, 1));
        let qp = [
            liquid * 10f64.powf(-9.0 * u(n, 2)) * 1.6,
            liquid * 10f64.powf(-6.0 * u(n, 3)),
        ];
        let (f, rest) = k::particles_2(&qp, liquid, kt, &cp, &phim, &xe, &a, &pie);
        // the truth: the law itself on dual numbers, in the two amounts and the liquid
        let [d0, d1, dl] = DN::inputs(&[qp[0], qp[1], liquid]);
        let c = |x: f64| DN::<f64, 3>::c(x);
        let exact = crate::paste::particles(
            &[d0, d1],
            dl,
            c(kt),
            &cp.map(c),
            &phim.map(c),
            &xe.map(c),
            &a.map(c),
            &pie.map(c),
        );
        close(f, exact.0, exact.0.abs(), 1e-13, "the particles' energy");
        let all = liquid + qp[0] + qp[1];
        for p in 0..2 {
            let exchange = exact.1[p] - exact.1[2];
            let scale = kt * cp[p] * (1.0 + (qp[p] / all).ln().abs()) + pie[p];
            close(
                kt * cp[p] * (qp[p] / all).ln() + rest[p],
                exchange,
                scale,
                1e-12,
                "share and rest of the exchange potential",
            );
        }
        // strike a population out: the energy and both rests are still numbers
        let mut gone = qp;
        gone[n % 2] = 0.0;
        let (f, rest) = k::particles_2(&gone, liquid, kt, &cp, &phim, &xe, &a, &pie);
        assert!(f.is_finite() && rest.iter().all(|r| r.is_finite()), "{f} {rest:?}");
    }
}

#[test]
fn the_pastes_energy_is_the_liquids_law_and_the_particles_law_added() {
    let (kt, cl, b) = (4.05e-21, [3.3e28, 1.0e28], [[0.0, 1.4e8], [1.4e8, 0.0]]);
    let (cp, phim, xe, a, pie) = ([7.07e19], [0.64], [0.58], [0.3], [2.0e3]);
    for n in 0..200 {
        let ql = [20e-6 * (0.1 + u(n, 1)), 20e-6 * 10f64.powf(-5.0 * u(n, 2))];
        let qp = [20e-6 * 0.4 * u(n, 3)];
        let liquid = ql[0] + ql[1];
        let (whole, mu_l, mu_p) = k::paste_2_1(&ql, &qp, kt, &cl, &b, &cp, &phim, &xe, &a, &pie);
        let (liquids, mu_alone) = k::mixing_2(&ql, kt, &cl, &b);
        let (particles, rest) = k::particles_1(&qp, liquid, kt, &cp, &phim, &xe, &a, &pie);
        close(
            whole,
            liquids + particles,
            liquids.abs() + particles.abs(),
            1e-14,
            "the energy in two parts",
        );
        // each liquid's potential is its own within the solution plus one number common to them all (pi); and the
        // particle's potential less pi is the exchange potential. The liquids' potentials are 1e8 times the
        // particles', so this way round only a few digits are left: which is why the kernel takes it directly.
        let pi = mu_l[0] - mu_alone[0];
        let scale = kt * cl[0] * (1.0 + (ql[0] / liquid).ln().abs()) + kt * cl[1] * (1.0 + (ql[1] / liquid).ln().abs());
        close(mu_l[1] - mu_alone[1], pi, scale, 1e-13, "one pi for every liquid");
        let exchange = kt * cp[0] * (qp[0] / (liquid + qp[0])).ln() + rest[0];
        close(mu_p[0] - pi, exchange, scale, 1e-13, "the particle's potential less pi");
    }
}
