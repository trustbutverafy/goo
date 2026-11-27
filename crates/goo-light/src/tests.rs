//! What the crate promises, as tests.

use crate::boundary::{matte, surface};
use crate::layer::{gained, ledger, star, Layer};
use crate::slab::{modes, slab, Paint};
use crate::Streams;
use goo_law::real::{Lanes, Pack, Real};

/// A slab of Henyey and Greenstein's paint with a beam inside it at `mu0`.
fn paint<const C: usize, const L: usize>(s: &Streams<C, L>, tau: f64, omega: f64, g: f64, mu0: f64) -> Layer<f64, C> {
    slab(s, &modes(s, &Paint::henyey_greenstein(omega, g)), tau, mu0)
}

/// A surface of index 1.5 over a slab over a matte ground: the reflectance under light equally bright from every
/// direction; and under a beam at 45 degrees, the whole reflectance and the radiance toward the steepest stream
/// as a share of a perfect matte white's.
fn read<const C: usize, const L: usize>(tau: f64, omega: f64, g: f64, rho: f64) -> [f64; 3] {
    let s = Streams::<C, L>::new();
    let n = C - 1;
    let (top, mu_in) = surface(&s, 1.5, std::f64::consts::FRAC_1_SQRT_2);
    let whole = star(&top, &star(&paint(&s, tau, omega, g, mu_in), &matte(&s, rho)));
    let even = s.even();
    let under_even: f64 = (0..n)
        .map(|j| even[j] * (0..C).map(|i| whole.r[i][j]).sum::<f64>())
        .sum();
    let under_beam: f64 = (0..C).map(|i| whole.r[i][n]).sum();
    [under_even, under_beam, whole.r[n - 1][n] / even[n - 1]]
}

const SCENES: [(&str, f64, f64, f64, f64); 4] = [
    ("a thick white", 200.0, 0.99995, 0.55, 0.5),
    ("a red earth", 60.0, 0.80, 0.70, 0.8),
    ("a thin glaze", 0.5, 0.30, 0.80, 0.85),
    ("a thin white wash over dark", 3.0, 0.9999, 0.55, 0.1),
];

#[test]
fn one_diffuse_direction_is_kubelka_and_munks_slab() {
    let s = Streams::<2, 2>::new();
    assert_eq!((s.mu[0], s.w[0]), (0.5, 1.0));
    let mut worst = 0.0f64;
    for (tau, omega, g) in [
        (200.0, 0.99995, 0.55),
        (60.0, 0.80, 0.70),
        (0.5, 0.30, 0.80),
        (3.0, 0.9999, 0.55),
        (0.01, 0.5, 0.0),
        (20.0, 1.0, 0.3),
        (1e-6, 0.9, 0.5),
        (5000.0, 0.999, 0.9),
        (0.03, 0.2, 0.1),
    ] {
        let l = paint(&s, tau, omega, g, 0.7);
        // after delta-M, the stream's coefficients: K = 2 (1 - omega) tau, S = omega tau (1 - 3 g / 4)
        let f = g * g;
        let (t1, o1, g1) = (
            (1.0 - omega * f) * tau,
            (1.0 - f) * omega / (1.0 - omega * f),
            (g - f) / (1.0 - f),
        );
        let (k, sc) = (2.0 * (1.0 - o1) * t1, o1 * t1 * (1.0 - 0.75 * g1));
        let x = (k * (k + 2.0 * sc)).sqrt();
        let u = if x > 1e-4 { x.tanh() / x } else { 1.0 - x * x / 3.0 };
        let den = 1.0 + (k + sc) * u;
        let (r, t) = (sc * u / den, 1.0 / (x.cosh() * den));
        worst = worst.max((l.r[0][0] - r).abs()).max((l.t[0][0] - t).abs());
        assert!(
            (l.r[0][0] - r).abs() < 1e-13 && (l.t[0][0] - t).abs() < 1e-13,
            "tau {tau}, omega {omega}, g {g}: R {} against {r}, T {} against {t}",
            l.r[0][0],
            l.t[0][0]
        );
    }
    eprintln!("one diffuse direction against Kubelka and Munk's closed form, nine slabs from 1e-6 to 5,000 thick: {worst:.1e} at most");
}

#[test]
fn the_product_is_a_monoid_and_no_layer_or_stack_yields_more_than_arrives() {
    fn check<const C: usize, const L: usize>() {
        let s = Streams::<C, L>::new();
        let (top, mu_in) = surface(&s, 1.5, std::f64::consts::FRAC_1_SQRT_2);
        let (a, b, c) = (
            paint(&s, 0.5, 0.30, 0.80, mu_in),
            paint(&s, 60.0, 0.80, 0.70, mu_in),
            matte(&s, 0.8),
        );
        let (left, right) = (
            star(&star(&top, &a), &star(&b, &c)),
            star(&top, &star(&a, &star(&b, &c))),
        );
        let apart = |x: &Layer<f64, C>, y: &Layer<f64, C>| {
            let m = |p: &[[f64; C]; C], q: &[[f64; C]; C]| {
                (0..C)
                    .flat_map(|i| (0..C).map(move |j| (i, j)))
                    .map(|(i, j)| (p[i][j] - q[i][j]).abs())
                    .fold(0.0, f64::max)
            };
            m(&x.r, &y.r)
                .max(m(&x.t, &y.t))
                .max(m(&x.rp, &y.rp))
                .max(m(&x.tp, &y.tp))
        };
        assert!(
            apart(&left, &right) < 1e-12,
            "{} directions: the two bracketings are {:e} apart",
            C - 1,
            apart(&left, &right)
        );
        assert!(
            star(&Layer::nothing(), &b) == b && star(&b, &Layer::nothing()) == b,
            "the layer that is not there changes nothing, to the bit"
        );
        assert!(
            apart(&star(&a, &b), &star(&b, &a)) > 1e-3,
            "a glaze over a body is not the body over the glaze"
        );
        for (name, layer) in [
            ("the surface", &top),
            ("the glaze", &a),
            ("the body", &b),
            ("the ground", &c),
            ("the stack", &left),
        ] {
            assert!(
                gained(layer) < 1e-13,
                "{} directions: {name} yields {:e} more than arrives",
                C - 1,
                gained(layer)
            );
        }
        assert!(gained(&top).abs() < 1e-13, "a smooth surface gives back all it takes");
    }
    check::<2, 2>();
    check::<3, 4>();
    check::<5, 8>();
    check::<9, 16>();
}

#[test]
fn four_directions_read_what_sixteen_read_to_a_few_thousandths() {
    // the numbers of spikes/light.rs (made there by doubling): sixteen directions, and four less sixteen
    let spike = [(0.9439, 0.0006), (0.1307, -0.0011), (0.2489, -0.0039), (0.3377, 0.0042)];
    for ((name, tau, omega, g, rho), (sixteen, four_less)) in SCENES.into_iter().zip(spike) {
        let (reference, four, one) = (
            read::<17, 32>(tau, omega, g, rho),
            read::<5, 8>(tau, omega, g, rho),
            read::<2, 2>(tau, omega, g, rho),
        );
        eprintln!(
            "{name}: under even light {:.4} with sixteen directions, {:+.4} with four, {:+.4} with one; toward a camera under a beam {:.4}, {:+.4} with four",
            reference[0], four[0] - reference[0], one[0] - reference[0], reference[2], four[2] - reference[2]
        );
        assert!(
            (reference[0] - sixteen).abs() < 1e-4,
            "{name}: sixteen directions read {} where the spike read {sixteen}",
            reference[0]
        );
        assert!(
            (four[0] - reference[0] - four_less).abs() < 1e-4,
            "{name}: four less sixteen is {} where the spike had {four_less}",
            four[0] - reference[0]
        );
        assert!((four[0] - reference[0]).abs() < 5e-3 && (four[2] - reference[2]).abs() < 1.5e-2);
    }
}

#[test]
fn the_ledger_of_a_stack_closes_and_the_surface_absorbs_nothing() {
    fn check<const C: usize, const L: usize>() {
        let s = Streams::<C, L>::new();
        let n = C - 1;
        let (top, mu_in) = surface(&s, 1.5, std::f64::consts::FRAC_1_SQRT_2);
        let layers = [
            top,
            paint(&s, 0.5, 0.30, 0.80, mu_in),
            paint(&s, 6.0, 0.80, 0.70, mu_in),
            matte(&s, 0.8),
        ];
        let whole = layers.iter().skip(1).fold(layers[0], |acc, l| star(&acc, l));
        for light in [std::array::from_fn(|i| if i == n { 1.0 } else { 0.0 }), s.even()] {
            let book = ledger(&layers, &light);
            let all = book.reflected.iter().sum::<f64>() + book.absorbed.iter().sum::<f64>() + book.through;
            assert!(
                (all - 1.0).abs() < 1e-13,
                "{n} directions: reflected, absorbed and passed add to {all}"
            );
            for i in 0..C {
                let direct: f64 = (0..C).map(|j| whole.r[i][j] * light[j]).sum();
                assert!(
                    (book.reflected[i] - direct).abs() < 1e-13,
                    "the light going up at the top is the stack's own reflection"
                );
            }
            assert!(
                book.absorbed[0].abs() < 1e-13 && book.absorbed[1..].iter().all(|a| *a > 0.0) && book.through == 0.0
            );
        }
    }
    check::<2, 2>();
    check::<5, 8>();
    check::<9, 16>();
}

#[test]
fn the_limits_hold() {
    let s = Streams::<5, 8>::new();
    // a slab of no thickness is the layer that is not there, to the bit
    assert!(paint(&s, 0.0, 0.8, 0.7, 0.8) == Layer::nothing());
    // an index of one is no surface, to the bit, and bends nothing
    let (none, mu_in) = surface(&s, 1.0, 0.6);
    assert!(none == Layer::nothing() && (mu_in - 0.6).abs() < 1e-15);
    // a thick slab hides what lies under it
    let thick = paint(&s, 400.0, 0.9, 0.6, 0.8);
    let (over_black, over_white) = (star(&thick, &matte(&s, 0.0)), star(&thick, &matte(&s, 1.0)));
    for i in 0..5 {
        for j in 0..5 {
            assert!((over_black.r[i][j] - over_white.r[i][j]).abs() < 1e-14);
        }
    }
    // paint that absorbs nothing over a ground that absorbs nothing sends everything back
    let clear = star(&paint(&s, 7.0, 1.0, 0.4, 0.8), &matte(&s, 1.0));
    for j in 0..5 {
        let back: f64 = (0..5).map(|i| clear.r[i][j]).sum();
        assert!((back - 1.0).abs() < 1e-12, "channel {j}: {back}");
    }
    // a beam goes through a slab that only absorbs as e^(-tau / mu0), and nothing comes back
    let dark = paint(&s, 2.0, 0.0, 0.0, 0.5);
    assert!((dark.t[4][4] - (-4.0f64).exp()).abs() < 1e-15 && dark.r.iter().flatten().all(|x| x.abs() < 1e-15));
    // and each diffuse stream through it as e^(-tau / mu) of its own direction
    for i in 0..4 {
        assert!((dark.t[i][i] - (-2.0 / s.mu[i]).exp()).abs() < 1e-15);
    }
}

#[test]
fn several_cells_at_a_time_give_the_bits_of_one_at_a_time() {
    /// A slab's thickness, scattering share and asymmetry, and its beam's cosine.
    type Cell = (f64, f64, f64, f64);
    fn bits<V: Pack + crate::Root>(cells: &[Cell]) -> Vec<Vec<u64>> {
        let s = Streams::<5, 8>::new();
        let pick = |f: &dyn Fn(&Cell) -> f64| V::load(&cells.iter().map(f).collect::<Vec<f64>>());
        let hg: Vec<([f64; 8], f64)> = cells
            .iter()
            .map(|c| crate::streams::henyey_greenstein::<8>(c.2))
            .collect();
        let paint = Paint::<V, 8> {
            omega: pick(&|c| c.1),
            chi: std::array::from_fn(|l| V::load(&hg.iter().map(|h| h.0[l]).collect::<Vec<f64>>())),
            forward: V::load(&hg.iter().map(|h| h.1).collect::<Vec<f64>>()),
        };
        let layer = slab(&s, &modes(&s, &paint), pick(&|c| c.0), pick(&|c| c.3));
        let twice = star(&layer, &layer);
        let mut out = vec![Vec::new(); V::CELLS];
        for m in [&layer.r, &layer.t, &twice.r, &twice.t, &twice.rp, &twice.tp] {
            for row in m.iter() {
                for x in row {
                    let mut lanes = vec![0.0; V::CELLS];
                    x.store(&mut lanes);
                    for (cell, v) in lanes.iter().enumerate() {
                        out[cell].push(v.to_bits());
                    }
                }
            }
        }
        out
    }
    // slabs thick and thin, one of no thickness, one that absorbs nothing, a beam steep and grazing
    let cells = [
        (200.0, 0.99995, 0.55, 0.9),
        (0.5, 0.30, 0.80, 0.3),
        (0.0, 0.80, 0.70, 0.7),
        (7.0, 1.0, 0.4, 0.05),
    ];
    let one_at_a_time: Vec<Vec<u64>> = cells.iter().flat_map(|c| bits::<f64>(&[*c])).collect();
    assert!(
        bits::<Lanes<4>>(&cells) == one_at_a_time,
        "four at a time (arrays) is not one at a time"
    );
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    assert!(
        bits::<goo_law::real::avx2::F4>(&cells) == one_at_a_time,
        "four at a time (AVX2) is not one at a time"
    );
    assert!(one_at_a_time.iter().flatten().all(|b| f64::from_bits(*b).is_finite()));
    let _ = <f64 as Real>::c(0.0);
}

/// The CIE's own tables, where a local copy is present (they are CC BY-SA 4.0 and not in this repository):
/// `out/cie/` holds what https://files.cie.co.at/Publications-datasets/ serves under these two names.
fn cie_table(name: &str, columns: usize) -> Option<Vec<(f64, Vec<f64>)>> {
    let path = format!("{}/../../out/cie/{name}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path)
        .map_err(|_| eprintln!("skipped: no {path}"))
        .ok()?;
    Some(
        text.lines()
            .filter_map(|l| {
                let v: Vec<f64> = l.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                (v.len() > columns).then(|| (v[0] * 1e-9, v[1..=columns].to_vec()))
            })
            .collect(),
    )
}

#[test]
fn the_stand_ins_are_this_far_from_the_cies_tables() {
    use crate::camera::{black_body, Camera};
    let (Some(cmf), Some(d65)) = (
        cie_table("CIE_xyz_1931_2deg.csv", 3),
        cie_table("CIE_std_illum_D65.csv", 1),
    ) else {
        return;
    };
    // a table read between its points by a straight line
    let read = |t: &[(f64, Vec<f64>)], lam: f64, k: usize| -> f64 {
        let i = t.partition_point(|row| row.0 <= lam).clamp(1, t.len() - 1);
        let (a, b) = (&t[i - 1], &t[i]);
        a.1[k] + (b.1[k] - a.1[k]) * (lam - a.0) / (b.0 - a.0)
    };
    let centres: Vec<f64> = (0..18).map(|b| (390.0 + 20.0 * b as f64) * 1e-9).collect();
    let widths = vec![20e-9; 18];
    let table = |lam: f64| -> [f64; 3] { std::array::from_fn(|k| read(&cmf, lam, k)) };
    let daylight = |lam: f64| read(&d65, lam, 0);
    let truth = Camera::with(&centres, &widths, table, daylight);
    // CIELAB from linear sRGB is not needed: the cameras give tristimulus values, adapted alike by `rgb`; compare
    // in CIELAB of the adapted values, taken back through the display's own matrix
    let lab = |camera: &Camera, reading: &[f64]| -> [f64; 3] {
        let rgb = camera.rgb(reading);
        // linear sRGB to XYZ (D65), by the same primaries the camera uses
        let m = [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ];
        let xyz: [f64; 3] = std::array::from_fn(|i| (0..3).map(|k| m[i][k] * rgb[k]).sum());
        let white = [0.95047, 1.0, 1.08883];
        let f = |v: f64| {
            if v > (6.0f64 / 29.0).powi(3) {
                v.cbrt()
            } else {
                v / (3.0 * (6.0f64 / 29.0).powi(2)) + 4.0 / 29.0
            }
        };
        let (fx, fy, fz) = (f(xyz[0] / white[0]), f(xyz[1] / white[1]), f(xyz[2] / white[2]));
        [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
    };
    let apart = |a: [f64; 3], b: [f64; 3]| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt();
    let mid: Vec<f64> = (0..18).map(|b| 390.0 + 20.0 * b as f64).collect();
    let ramp = |lo: f64, hi: f64, at: f64, soft: f64| -> Vec<f64> {
        mid.iter()
            .map(|m| lo + (hi - lo) / (1.0 + (-(m - at) / soft).exp()))
            .collect()
    };
    let bump = |at: f64, wide: f64| -> Vec<f64> {
        mid.iter()
            .map(|m| 0.05 + 0.75 * (-0.5 * ((m - at) / wide).powi(2)).exp())
            .collect()
    };
    let spectra: Vec<(&str, Vec<f64>)> = vec![
        ("paper", vec![0.9; 18]),
        ("grey", vec![0.2; 18]),
        ("a red earth wash", ramp(0.36, 0.67, 590.0, 25.0)),
        ("a red earth stroke", ramp(0.04, 0.22, 610.0, 25.0)),
        ("a yellow", ramp(0.05, 0.85, 510.0, 8.0)),
        ("an orange", ramp(0.05, 0.85, 570.0, 8.0)),
        ("a red", ramp(0.04, 0.8, 610.0, 8.0)),
        ("a green", bump(530.0, 30.0)),
        ("a blue", bump(450.0, 25.0)),
        ("a violet", bump(410.0, 20.0)),
    ];
    let mut report = String::new();
    for (name, camera, limit) in [
        (
            "the analytic observer under the CIE's D65",
            Camera::under(&centres, &widths, daylight),
            1.2,
        ),
        (
            "the CIE's observer under a 6504 K black body",
            Camera::with(&centres, &widths, table, |lam| black_body(6504.0, lam)),
            6.5,
        ),
        ("both stand-ins", Camera::daylight(&centres, &widths), 6.5),
    ] {
        let far: Vec<(f64, &str)> = spectra
            .iter()
            .map(|(what, r)| (apart(lab(&truth, r), lab(&camera, r)), *what))
            .collect();
        let worst = far.iter().fold((0.0, ""), |m, f| if f.0 > m.0 { *f } else { m });
        let mean = far.iter().map(|f| f.0).sum::<f64>() / far.len() as f64;
        report += &format!(
            "\n   {name}: {mean:.2} on average, {:.2} at worst ({}); the red earth wash {:.2}",
            worst.0, worst.1, far[2].0
        );
        assert!(worst.0 < limit, "{name}: {} is {:.2} from the CIE's", worst.1, worst.0);
    }
    eprintln!(
        "CIELAB differences from the CIE's observer under the CIE's D65, ten paint-like spectra in 18 bands:{report}"
    );
}
