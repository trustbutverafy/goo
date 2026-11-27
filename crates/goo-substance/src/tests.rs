//! What the library promises, as tests.

use crate::library::{gum_arabic, gum_arabic_of, gum_chi, hematite, rutile, water};
use crate::{Paste, K_B, T_ROOM};
use goo_law::real::exp;
use goo_world::diffuse::Paste as _;
use goo_world::exchange;

fn close(got: f64, want: f64, tol: f64, what: &str) {
    assert!(
        (got - want).abs() <= tol * want.abs().max(f64::MIN_POSITIVE),
        "{what}: got {got:e}, the Python has {want:e}"
    );
}

fn python(name: &str) -> Option<Vec<Vec<f64>>> {
    let path = format!("{}/../../out/law/{name}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path)
        .map_err(|_| eprintln!("skipped: no {path}"))
        .ok()?;
    Some(
        text.lines()
            .map(|l| l.split_whitespace().map(|x| x.parse().unwrap()).collect())
            .collect(),
    )
}

/// A file the Python's scripts wrote, as text; None (and a note) where it has not been written.
fn python_text(name: &str) -> Option<String> {
    let path = format!("{}/../../out/law/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path)
        .map_err(|_| eprintln!("skipped: no {path}"))
        .ok()
}

#[test]
fn with_gum_arabic_as_the_python_has_it_the_library_gives_the_pythons_numbers() {
    // compare/substances_python.py writes them
    let Some(rows) = python("python_substances.txt") else {
        return;
    };
    let paste = Paste::of([water(), gum_arabic_of(f64::INFINITY)], [rutile(), hematite()]);
    let head = &rows[0];
    let air = paste.air(0, 0.5, 5e-3).unwrap();
    close(paste.kt, head[0], 1e-14, "kT");
    close(air.rate, head[2], 1e-12, "the evaporation rate over the density");
    close(air.v_over_kt, head[3], 1e-12, "water's v / kT");
    close(paste.cl[0], head[4], 1e-12, "water's molecules per volume");
    assert_eq!(paste.cl[1], 0.0, "a macromolecular phase has no entropy of its own");
    close(paste.cp[0], head[6], 1e-12, "rutile's particles per volume");
    close(paste.cp[1], head[7], 1e-12, "hematite's particles per volume");
    close(paste.b[0][1], head[8], 1e-12, "the pair term of water and gum arabic");
    for p in 0..2 {
        let h = &head[9 + 4 * p..13 + 4 * p];
        close(paste.phim[p], h[0], 1e-12, "packing");
        close(paste.xe[p], h[1], 1e-12, "entry point");
        close(paste.a[p], h[2], 1e-9, "the linear term");
        close(paste.pie[p], h[3], 1e-12, "entry pressure");
    }
    close(gum_chi(0.0), head[17], 1e-12, "chi");
    close(
        paste.liquids[1].glass.unwrap(),
        head[18],
        1e-12,
        "the glass composition",
    );
    for r in &rows[1..] {
        let q: [f64; 4] = std::array::from_fn(|i| r[i] * 30e-6);
        let (ql, qp) = ([q[0], q[1]], [q[2], q[3]]);
        close(paste.liquid_viscosity(&ql), r[4], 1e-11, "the liquids' viscosity");
        close(paste.viscosity(&ql, &qp), r[5], 1e-11, "the paste's viscosity");
        close(paste.packing(&qp), r[6], 1e-12, "the mixture's packing");
        let (ml, mp) = paste.mobilities(&ql, &qp);
        close(ml[0], r[7], 1e-11, "water's mobility");
        assert_eq!((ml[1], r[8]), (0.0, 0.0), "a macromolecular phase does not move");
        close(mp[0], r[9], 1e-11, "rutile's mobility");
        close(mp[1], r[10], 1e-11, "hematite's mobility");
    }
    eprintln!("the library with gum arabic as a macromolecular phase: {} of the Python's numbers, the same to 1e-11 or better", 19 + 6 * (rows.len() - 1));
}

#[test]
fn gum_arabic_holds_the_water_its_source_says_and_moves_as_its_radius_says() {
    let paste = Paste::of([water(), gum_arabic()], []);
    let (w, g) = (paste.liquids[0], paste.liquids[1]);
    // 13.5 g of water to 100 g of dry gum, as volumes: the water's activity there is the 50 % it was measured at
    let cell = [0.135 / w.rho * 1e-3, 1.0 / g.rho * 1e-3];
    let (_, mu, _) = paste.potential(0, &cell, &[]);
    let activity = exp(mu * w.molecular_volume() / paste.kt);
    assert!((activity - 0.5).abs() < 1e-12, "water's activity is {activity}");
    // dilute in water it diffuses by Stokes and Einstein with the radius measured
    let dilute = [1.0, 1e-10];
    let (mobility, _) = paste.mobilities(&dilute, &[]);
    let kt_c = paste.kt_c();
    let (d_water, d_gum) = (mobility[0] * kt_c[0], mobility[1] * kt_c[1]);
    let stokes_einstein = K_B * T_ROOM / (6.0 * std::f64::consts::PI * w.eta * 15e-9);
    assert!(
        (d_gum / stokes_einstein - 1.0).abs() < 1e-8,
        "{d_gum:e} against {stokes_einstein:e}"
    );
    // what the molecule changes in the bench paste as it is laid: the water's potential hardly at all
    let (ql, qp) = ([18e-6, 1.5e-6], [10.5e-6]);
    let ours = Paste::of([water(), gum_arabic()], [rutile()]);
    let theirs = Paste::of([water(), gum_arabic_of(f64::INFINITY)], [rutile()]);
    let a = |p: &Paste<2, 1>| exp(p.potential(0, &ql, &qp).1 * w.molecular_volume() / p.kt);
    eprintln!(
        "gum arabic with a molecule of {:.1e} m^3 ({:.0} water molecules): kT c = {:.3e} Pa; dilute in water it diffuses at {d_gum:.2e} m^2/s (water's own molecules {d_water:.2e}); it holds 13.5 g of water per 100 g at an activity of {activity:.12}; chi {:.6} (without the molecule {:.6}), glass below a water share of {:.5} ({:.5}); the water's activity in the bench paste as laid {:.8} ({:.8})",
        g.molecular_volume(), g.molecular_volume() / w.molecular_volume(), kt_c[1], gum_chi(w.molecular_volume() / g.molecular_volume()), gum_chi(0.0),
        g.glass.unwrap(), gum_arabic_of(f64::INFINITY).glass.unwrap(), a(&ours), a(&theirs)
    );
    assert!((a(&ours) - a(&theirs)).abs() < 1e-4);
}

#[test]
fn nothing_moves_in_a_glass_or_in_a_packed_bed() {
    let paste = Paste::of([water(), gum_arabic()], [rutile()]);
    let glass = paste.liquids[1].glass.unwrap();
    let h = 20e-6;
    // drying the liquid toward its glass composition: every mobility falls, and at the composition is nothing
    let mut last = ([f64::INFINITY; 2], [f64::INFINITY; 1]);
    for n in 0..=40 {
        let water_share = glass + (0.9 - glass) * (1.0 - n as f64 / 40.0);
        let m = paste.mobilities(&[water_share * 0.9 * h, (1.0 - water_share) * 0.9 * h], &[0.1 * h]);
        assert!(
            m.0[0] <= last.0[0] && m.0[1] <= last.0[1] && m.1[0] <= last.1[0],
            "a mobility rose as the liquid dried: {m:?} after {last:?}"
        );
        last = m;
    }
    assert_eq!(
        last,
        ([0.0; 2], [0.0; 1]),
        "at its glass composition the liquid moves nothing"
    );
    // filling water with pigment toward its packing: the pigment's mobility falls to nothing; the water's own,
    // which is in the liquid's viscosity, does not change
    let free = paste.mobilities(&[h, 0.0], &[1e-6 * h]);
    let mut last = f64::INFINITY;
    for n in 0..=40 {
        let x = paste.phim[0] * n as f64 / 40.0;
        let m = paste.mobilities(&[(1.0 - x) * h, 0.0], &[x * h]);
        assert!(m.1[0] <= last && m.0[0] == free.0[0]);
        last = m.1[0];
    }
    assert_eq!(last, 0.0, "packed, the pigment does not move");
    assert!(
        paste.viscosity(&[0.0, 0.0], &[h]).is_infinite() && paste.mobilities(&[0.0, 0.0], &[h]) == ([0.0; 2], [0.0; 1]),
        "a powder does not flow"
    );
    eprintln!(
        "rutile packs at {:.4} and its liquid has to be forced in past {:.3e} Pa; in water it moves at {:.3e} m^2/(Pa s) when dilute (D = {:.2e} m^2/s) and water's molecules at {:.3e}",
        paste.phim[0], paste.pie[0], free.1[0], free.1[0] * paste.kt_cp()[0], free.0[0]
    );
}

#[test]
fn a_cell_of_the_librarys_paste_dries_to_the_airs_humidity_as_the_pythons_does() {
    // the bench paste: water, gum arabic and rutile at 18, 1.5 and 10.5 um, under air at 50 % beyond 5 mm of still air
    let paste = Paste::of([water(), gum_arabic()], [rutile()]);
    let air = paste.air(0, 0.5, 5e-3).unwrap();
    let (gum, pigment) = (1.5e-6, [10.5e-6]);
    let mut water_held = 18e-6;
    let mut track = Vec::new();
    for _ in 0..300 {
        let x = exchange::step(water_held, &air, 2.0, |q| paste.potential(0, &[q, gum], &pigment));
        water_held -= x.left;
        track.push(water_held);
    }
    let activity = exp(air.v_over_kt * paste.potential(0, &[water_held, gum], &pigment).1);
    assert!(
        (activity - 0.5).abs() < 1e-4,
        "the film's activity of water at the end is {activity}"
    );
    let dried = paste.mobilities(&[water_held, gum], &pigment);
    eprintln!(
        "the library's bench paste after 600 s: {:.4} um of water of 18, at an activity of {activity:.6}; its liquid's viscosity then {:e} Pa s and its mobilities {dried:?}",
        water_held * 1e6,
        paste.liquid_viscosity(&[water_held, gum])
    );
    // the Python's run of the same cell (compare/dry_python.py), whose gum arabic has no molecule
    let Some(rows) = python("python_dry_2.txt") else { return };
    let worst = rows[11..]
        .iter()
        .zip(&track)
        .map(|(r, ours)| (r[1] - ours).abs() / 18e-6)
        .fold(0.0, f64::max);
    eprintln!("    against the Python's run step by step: {worst:.1e} of the water at the start, at worst");
    assert!(worst < 0.02);
}

/// Glass as the mixture's (docs/LIVING.md, R1).
mod glass {
    use crate::library::{gum_arabic, water};
    use crate::optics::Dielectric;
    use crate::{Liquid, Paste};
    use goo_law::real::{exp, ln};

    /// A second liquid for a binder to hold: it does not evaporate, and says of glass what the test gives it to
    /// say. No substance of the library, and its numbers are nobody's.
    fn second(glass: Option<f64>, plasticises: Option<f64>) -> Liquid {
        Liquid {
            name: "second",
            rho: 1100.0,
            molar_mass: 0.9,
            hydrodynamic_radius: None,
            eta: 0.05,
            glass,
            plasticises,
            volatile: None,
            surface_tension: None,
            optics: Dielectric::Binder { n_d: 1.48 },
            sources: &[],
        }
    }

    /// The rule as it stood when it knew only a binder and its solvent (commit 4899cc6), line for line.
    fn before<const NL: usize>(of: &[Liquid; NL], liquids: &[f64; NL]) -> f64 {
        let all: f64 = liquids.iter().sum();
        if all <= 0.0 {
            return f64::INFINITY;
        }
        let mut log = 0.0;
        for i in 0..NL {
            let y = liquids[i] / all;
            log += y * ln(of[i].eta);
            if let (Some(glass), true) = (of[i].glass, liquids[i] > 0.0) {
                let solvent = 1.0 - y;
                if solvent <= glass {
                    return f64::INFINITY;
                }
                log += y * glass / (solvent - glass);
            }
        }
        if log < 690.0 {
            exp(log)
        } else {
            f64::INFINITY
        }
    }

    /// The rule as the mathematics has it: the logarithm of the viscosity (infinite for a glass), from the
    /// distance D of the mixture from a glass.
    fn stated<const NL: usize>(of: &[Liquid; NL], liquids: &[f64; NL]) -> (f64, f64) {
        let all: f64 = liquids.iter().sum();
        let (mut log, mut hard, mut distance) = (0.0, 0.0, 0.0);
        for (l, q) in of.iter().zip(liquids) {
            let y = q / all;
            log += y * ln(l.eta);
            match (l.glass, l.plasticises) {
                (Some(s), _) => {
                    hard += y * s / (1.0 - s);
                    distance -= y * s / (1.0 - s);
                }
                (None, by) => distance += y * by.unwrap_or(1.0),
            }
        }
        if distance > 0.0 {
            (log + hard / distance, distance)
        } else {
            (f64::INFINITY, distance)
        }
    }

    /// Shares of three liquids on a grid of the triangle, its edges and corners among them, at a thickness.
    fn triangle(n: usize, h: f64) -> impl Iterator<Item = [f64; 3]> {
        (0..=n).flat_map(move |a| {
            (0..=n - a).map(move |b| {
                [
                    a as f64 / n as f64 * h,
                    b as f64 / n as f64 * h,
                    (n - a - b) as f64 / n as f64 * h,
                ]
            })
        })
    }

    #[test]
    fn one_binder_among_liquids_that_say_nothing_has_the_viscosity_it_had_to_the_bit() {
        let two = [water(), gum_arabic()];
        let paste = Paste::of(two, []);
        let mut cells = 0;
        for h in [1.0, 8e-6, 30e-6, 3.3e-7] {
            for n in 0..=4000 {
                let w = n as f64 / 4000.0;
                let q = [w * h, (1.0 - w) * h];
                assert_eq!(
                    paste.liquid_viscosity(&q).to_bits(),
                    before(&two, &q).to_bits(),
                    "water {w} of {h} m"
                );
                cells += 1;
            }
        }
        // and with a third liquid that says nothing, there or not: it is solvent, as every other liquid was
        let three = [water(), gum_arabic(), second(None, None)];
        let paste = Paste::of(three, []);
        let mut glasses = 0;
        for h in [1.0, 8e-6, 30e-6] {
            for q in triangle(120, h) {
                let (now, then) = (paste.liquid_viscosity(&q), before(&three, &q));
                assert_eq!(now.to_bits(), then.to_bits(), "{q:?}");
                cells += 1;
                glasses += now.is_infinite() as usize;
            }
        }
        // the same binder named last, and first
        for order in [[2usize, 0, 1], [1, 2, 0]] {
            let named: [Liquid; 3] = order.map(|i| three[i]);
            let paste = Paste::of(named, []);
            for q in triangle(60, 20e-6) {
                let q = order.map(|i| q[i]);
                assert_eq!(
                    paste.liquid_viscosity(&q).to_bits(),
                    before(&named, &q).to_bits(),
                    "{q:?}"
                );
                cells += 1;
            }
        }
        eprintln!("one binder among liquids that say nothing: {cells} compositions, {glasses} of them glasses, every viscosity the bits the rule for a binder and its solvent gave");
    }

    #[test]
    fn a_dry_binder_is_a_glass_whatever_it_holds_that_does_not_soften_it() {
        let h = 10e-6;
        let silent = [water(), gum_arabic(), second(None, None)];
        let inert = [water(), gum_arabic(), second(None, Some(0.0))];
        let (was, is) = (Paste::of(silent, []), Paste::of(inert, []));
        let mut said = Vec::new();
        for f in [0.10, 0.19, 0.25, 0.50, 0.94] {
            let q = [0.0, (1.0 - f) * h, f * h];
            assert!(
                is.liquid_viscosity(&q).is_infinite(),
                "dry gum arabic holding {f} of a liquid that does not soften it flows"
            );
            said.push(format!("{f}: {:.1e}", was.liquid_viscosity(&q)));
        }
        // with water, the line is where the water is the gum's glass composition of the two of them: what only
        // dilutes does not move it
        let s = gum_arabic().glass.unwrap();
        for f in [0.0, 0.3, 0.6, 0.9] {
            let rest = 1.0 - f;
            let (below, above) = (s * (1.0 - 1e-9), s * (1.0 + 1e-9));
            assert!(is
                .liquid_viscosity(&[below * rest * h, (1.0 - below) * rest * h, f * h])
                .is_infinite());
            let just = is.liquid_viscosity(&[(above + 0.02) * rest * h, (1.0 - above - 0.02) * rest * h, f * h]);
            assert!(
                just.is_finite(),
                "at {f} of the second liquid, water 0.02 past the line: {just:e}"
            );
        }
        eprintln!("dry gum arabic holding a liquid that does not soften it is a glass at every share tried; were the liquid taken for solvent, its viscosity (Pa s) at each share would be {}", said.join(", "));
    }

    #[test]
    fn a_mixtures_viscosity_is_what_the_distance_from_glass_says_whatever_order_its_liquids_are_named_in() {
        let kinds = [
            ("softens half as water does", second(None, Some(0.5))),
            ("softens twice as water does", second(None, Some(2.0))),
            ("does not soften", second(None, Some(0.0))),
            ("is a glass-former below 0.4 of solvent", second(Some(0.4), None)),
        ];
        let mut worst: f64 = 0.0;
        let (mut flowing, mut glasses) = (0, 0);
        for (what, kind) in kinds {
            let liquids = [water(), gum_arabic(), kind];
            for order in [[0usize, 1, 2], [2, 0, 1], [1, 2, 0], [2, 1, 0]] {
                let named: [Liquid; 3] = order.map(|i| liquids[i]);
                let paste = Paste::of(named, []);
                for q in triangle(90, 20e-6) {
                    let q = order.map(|i| q[i]);
                    let got = paste.liquid_viscosity(&q);
                    let (log, distance) = stated(&named, &q);
                    if distance.abs() < 1e-12 || (log - 690.0).abs() < 1e-6 {
                        continue; // on the line itself, or at the edge of goo's exponential: rounding decides
                    }
                    if log < 690.0 {
                        assert!(
                            got.is_finite(),
                            "a second liquid that {what}, {q:?}: a glass where the rule has {log}"
                        );
                        worst = worst.max((ln(got) - log).abs());
                        flowing += 1;
                    } else {
                        assert!(
                            got.is_infinite(),
                            "a second liquid that {what}, {q:?}: flows where the rule has a glass"
                        );
                        glasses += 1;
                    }
                }
            }
        }
        assert!(worst < 1e-8, "{worst:e}");
        eprintln!("water, gum arabic and a second liquid of four kinds, named in four orders: {flowing} compositions flow and {glasses} are glasses as the rule states; the viscosity's logarithm is the rule's to {worst:.1e}");
    }

    #[test]
    fn a_film_only_stiffens_as_its_water_leaves_and_ends_a_glass_unless_what_its_binder_holds_softens_it() {
        let kinds = [
            (second(None, None), false),
            (second(None, Some(0.5)), false),
            (second(None, Some(0.0)), true),
            (second(Some(0.4), None), true),
        ];
        for (kind, always) in kinds {
            let paste = Paste::of([water(), gum_arabic(), kind], []);
            for n in 0..=20 {
                // what does not evaporate: gum arabic and the second liquid, in every proportion
                let f = n as f64 / 20.0;
                let mut last = 0.0;
                for k in 0..=400 {
                    let w = 0.95 * (1.0 - k as f64 / 400.0);
                    let eta = paste.liquid_viscosity(&[w, (1.0 - w) * (1.0 - f), (1.0 - w) * f]);
                    assert!(eta >= last, "the liquid thinned as it dried: {eta:e} after {last:e}");
                    last = eta;
                }
                // a film with no glass-former in it is no glass, dry or not
                if always && (f < 1.0 || kind.glass.is_some()) {
                    assert!(
                        last.is_infinite(),
                        "dry, with {f} of it the second liquid, the film flows"
                    );
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "says so with `glass`")]
    fn a_liquid_cannot_say_it_hardens_a_mixture_by_plasticising_less_than_nothing() {
        Paste::of([water(), second(None, Some(-0.5))], []);
    }
}

/// The world's steps on the library's pastes.
mod world {
    use crate::library::{gum_arabic, rutile, water};
    use crate::{Paste, K_B, T_ROOM};
    use goo_core::Pool;
    use goo_world::diffuse::{step_panel, stored, Paste as Law};
    use goo_world::panel::Panel;

    const DX: f64 = 0.25e-3;
    const H: f64 = 20e-6;

    /// Steps a panel; returns the energy released, the least fall in a step over the size of the sum, and the
    /// steps shortened. Every amount stays a number at or above nothing, and every substance is conserved.
    fn run<const P: usize, const NL: usize, const NP: usize>(
        panel: &mut Panel<P>,
        law: &impl Law<NL, NP>,
        dt: f64,
        steps: usize,
    ) -> (f64, usize) {
        let pool = Pool::new(4);
        let start: [f64; P] = std::array::from_fn(|i| panel.total(i));
        let (mut energy, size) = stored(panel, law, pool);
        let (first, mut shortened) = (energy, 0);
        for _ in 0..steps {
            let (d, after) = step_panel(panel, energy, dt, law, pool);
            assert!(
                d.dissipated >= -64.0 * f64::EPSILON * size,
                "the stored energy rose by {:e}",
                -d.dissipated
            );
            energy = after;
            shortened += (d.taken < 1.0) as usize;
        }
        for (i, was) in start.iter().enumerate() {
            assert!(
                panel.plane(i).iter().all(|q| q.is_finite() && *q >= 0.0),
                "an amount of substance {i} is negative or not a number"
            );
            assert!(
                *was == 0.0 || (panel.total(i) / was - 1.0).abs() < 1e-12,
                "substance {i} was not conserved"
            );
        }
        (first - energy, shortened)
    }

    #[test]
    fn a_trace_of_gum_arabic_in_water_spreads_at_its_own_diffusivity() {
        // one part in 100,000: below that its molecules do not meet (N phi (1 - 2 chi) is 0.014 there)
        let paste = Paste::of([water(), gum_arabic()], []);
        let (share, wave) = (1e-5, std::f64::consts::PI * 8.0 / (64.0 * DX));
        let ripple = |x: usize| (wave * (x as f64 + 0.5) * DX).cos();
        let mut panel = Panel::<2>::from_fn(64, 4, DX, |x, _| {
            let g = share * (1.0 + 0.2 * ripple(x));
            [(1.0 - g) * H, g * H]
        });
        let height = |p: &Panel<2>| {
            p.plane(1)[..64]
                .iter()
                .enumerate()
                .map(|(x, q)| (q / H - share) * ripple(x))
                .sum::<f64>()
        };
        let before = height(&panel);
        let (_, shortened) = run(&mut panel, &paste, 200.0, 150);
        let rate = -(height(&panel) / before).ln() / 3e4;
        let d = K_B * T_ROOM / (6.0 * std::f64::consts::PI * paste.liquids[0].eta * 15e-9);
        eprintln!("a trace of gum arabic in water: a ripple 16 cells long decays at {:.3} of D k^2, D = {d:.3e} m^2/s by Stokes and Einstein with its measured radius; steps shortened {shortened}", rate / (d * wave * wave));
        assert!((0.97..1.04).contains(&(rate / (d * wave * wave))) && shortened == 0);
    }

    #[test]
    fn a_gum_wash_meets_water_and_the_two_mix() {
        // a fifth of gum arabic on the left, plain water on the right, in a film that is level
        let paste = Paste::of([water(), gum_arabic()], []);
        let mut panel = Panel::<2>::from_fn(64, 4, DX, |x, _| if x < 32 { [0.8 * H, 0.2 * H] } else { [H, 0.0] });
        let mut report = String::new();
        let mut shortened = 0;
        for minutes in [1, 10, 60] {
            let steps = (minutes * 60 - (panel_time(&report))) / 2;
            let (_, s) = run(&mut panel, &paste, 2.0, steps);
            shortened += s;
            let gum = panel.plane(1);
            let crossed = gum[32..64].iter().sum::<f64>() / (0.2 * H);
            report += &format!(" after {minutes} min {crossed:.2} cells' worth of gum has crossed (the first cell of the water holds {:.4} of gum);", gum[32] / H);
        }
        eprintln!("a gum arabic wash (20 %) beside water:{report} steps shortened {shortened}");
        let gum = panel.plane(1);
        assert!(gum[32] > 0.0 && gum[40] > 0.0, "the gum entered water that had none");
        assert!(
            gum[..64].windows(2).all(|w| w[1] <= w[0] * (1.0 + 1e-9)),
            "the gum's profile falls from the wash to the water, without a bump"
        );
    }
    /// The minutes already run, read back from the report so far.
    fn panel_time(report: &str) -> usize {
        report
            .rsplit("after ")
            .next()
            .and_then(|t| t.split(' ').next())
            .and_then(|m| m.parse::<usize>().ok())
            .map_or(0, |m| m * 60)
    }

    #[test]
    fn a_wet_stroke_beside_a_dried_wash_keeps_its_pigment() {
        // the bench paste laid thick on the left and thin on the right, dried under the air: the thin side becomes
        // a glass with its pigment packed long before the thick side does
        use goo_world::exchange;
        let paste = Paste::of([water(), gum_arabic()], [rutile()]);
        let air = paste.air(0, 0.5, 5e-3).unwrap();
        let laid = [18e-6, 1.5e-6, 10.5e-6];
        let thick = |x: usize| if x < 32 { 1.0 } else { 1.0 / 3.0 };
        let mut panel = Panel::<3>::from_fn(64, 4, DX, |x, _| laid.map(|q| q * thick(x)));
        let pool = Pool::new(4);
        let (mut shortened, mut worst) = (0, 0.0f64);
        for step in 0..450 {
            exchange::step_panel(
                &mut panel,
                0,
                &air,
                2.0,
                |cell: &[f64; 3], w| paste.potential(0, &[w, cell[1]], &[cell[2]]),
                pool,
            );
            let (energy, _) = stored(&panel, &paste, pool);
            let (d, _) = step_panel(&mut panel, energy, 2.0, &paste, pool);
            shortened += (d.taken < 1.0) as usize;
            for i in 0..3 {
                if let Some(at) = panel.plane(i).iter().position(|q| !(q.is_finite() && *q >= 0.0)) {
                    panic!(
                        "step {step}: substance {i} in cell {} is {:e}",
                        at % 64,
                        panel.plane(i)[at]
                    );
                }
            }
            let (gum, pigment) = (panel.plane(1), panel.plane(2));
            for x in 0..64 {
                worst = worst
                    .max((gum[x] / (laid[1] * thick(x)) - 1.0).abs())
                    .max((pigment[x] / (laid[2] * thick(x)) - 1.0).abs());
            }
        }
        eprintln!("a thick stroke beside a thin wash of the bench paste, dried for 900 s: a cell's gum arabic or pigment changed by {worst:.1e} of what it was laid with at most; steps shortened {shortened}");
        // measured: 5 %, in the wash's cell at the stroke's edge. Water and gum arabic do change places across that
        // edge while both sides are still liquid (the first 150 s); then the wash is a glass and its faces are shut.
        // With a constant mobility for the pigment in place of the map, the pigment was off by a factor of hundreds.
        assert!(
            worst < 0.1,
            "the gum or the pigment was carried across the stroke's edge: {worst}"
        );
    }
}

/// Scattering by a sphere.
mod mie {
    use super::python_text;
    use crate::mie::{complex, gauss_legendre, sin_cos, sphere};

    #[test]
    fn goos_sine_and_cosine_are_within_a_place_of_the_systems() {
        let mut worst = 0.0f64;
        for n in 0..200_000 {
            let x = 1e-3 * 10f64.powf(6.5 * (n as f64 * 0.618_033_988_749_895).fract());
            let (s, c) = sin_cos(x);
            worst = worst.max((s - x.sin()).abs()).max((c - x.cos()).abs());
        }
        assert_eq!(sin_cos(0.0), (0.0, 1.0));
        assert!(worst < 4e-16, "{worst:e}");
    }

    #[test]
    fn a_sphere_scatters_as_the_pythons_mie_says_and_its_pattern_has_the_moments_it_should() {
        let Some(text) = python_text("python_optics.txt") else {
            return;
        };
        let (mut count, mut worst, mut worst_g, mut worst_moment) = (0, 0.0f64, 0.0f64, 0.0f64);
        for line in text.lines().filter(|l| l.starts_with("mie ")) {
            let v: Vec<f64> = line.split_whitespace().skip(1).map(|x| x.parse().unwrap()).collect();
            let s = sphere(complex(v[0], v[1]), v[2], 6);
            worst = worst
                .max((s.q_ext / v[3] - 1.0).abs())
                .max((s.q_sca / v[4] - 1.0).abs());
            worst_g = worst_g.max((s.g - v[5]).abs());
            // the pattern: its first moment is the mean cosine the coefficients give, and the zeroth is 1
            worst_moment = worst_moment.max((s.chi[1] - s.g).abs()).max((s.chi[0] - 1.0).abs());
            assert!(
                s.chi.iter().all(|c| c.abs() <= 1.0 + 1e-12),
                "a moment is a mean of a polynomial between -1 and 1: {:?}",
                s.chi
            );
            count += 1;
        }
        eprintln!("{count} spheres, sizes 0.01 to 150, clear and absorbing: efficiencies within {worst:.1e} of the Python's, mean cosine within {worst_g:.1e}; the pattern's first moment within {worst_moment:.1e} of the mean cosine");
        assert!(count == 64 && worst < 1e-9 && worst_g < 1e-9 && worst_moment < 1e-9);
    }

    #[test]
    fn crowded_spheres_scatter_less_forward_as_percus_and_yevick_say() {
        use crate::mie::{sphere_among, structure_factor};
        // the exact limit at Q = 0, and 1 far out; nothing changes with no crowding
        for phi in [0.01f64, 0.1, 0.3, 0.5] {
            let exact = (1.0 - phi).powi(4) / (1.0 + 2.0 * phi).powi(2);
            assert!(
                (structure_factor(0.0, phi) / exact - 1.0).abs() < 1e-12,
                "{phi}: {} against {exact}",
                structure_factor(0.0, phi)
            );
            assert!((structure_factor(200.0, phi) - 1.0).abs() < 0.02);
            // the two ways of working it meet at Q = 2
            assert!((structure_factor(2.0 - 1e-9, phi) - structure_factor(2.0, phi)).abs() < 1e-8);
            // the first peak, where neighbours stand a diameter apart, rises with crowding
            let peak = (50..90)
                .map(|k| structure_factor(0.1 * k as f64, phi))
                .fold(0.0, f64::max);
            assert!(peak > 1.0 && (phi < 0.2 || peak > 1.2), "{phi}: {peak}");
        }
        assert_eq!(structure_factor(3.0, 0.0), 1.0);
        let (alone, same) = (
            sphere(complex(1.8, 0.0), 2.5, 6),
            sphere_among(complex(1.8, 0.0), 2.5, 6, 0.0),
        );
        assert!(alone.q_sca == same.q_sca && alone.chi == same.chi && same.among == 1.0);
        // a small sphere scatters evenly, so crowding takes about S(0) of it; a large one scatters into a narrow
        // forward cone only, which is what crowding takes
        let small = sphere_among(complex(1.8, 0.0), 0.05, 4, 0.2);
        assert!(
            (small.among / structure_factor(0.0, 0.2) - 1.0).abs() < 0.01,
            "{}",
            small.among
        );
    }

    #[test]
    fn crowding_a_white_pigment_takes_this_much_of_its_scattering() {
        use crate::library::rutile;
        use crate::mie::sphere_among;
        use goo_law::real::{exp, ln};
        // rutile's population at 550 nm, in gum arabic (1.50) and in water (1.335): what is left of its scattering
        // for each unit of its volume, and of its mean cosine, as it crowds; each size as if all were its size
        let p = rutile();
        let (lam, sizes) = (550e-9, 24);
        let s = ln(p.sigma_g);
        let mut table = String::new();
        for host in [1.50, 1.335] {
            let mut alone = (0.0, 0.0);
            let mut rows = Vec::new();
            for phi in [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5] {
                let (mut scattered, mut cosine) = (0.0, 0.0);
                // the volume distribution of sizes, by plain equal steps in its logarithm over three deviations
                for k in 0..sizes {
                    let t = -3.0 + 6.0 * (k as f64 + 0.5) / sizes as f64;
                    let (d, weight) = (p.d50 * exp(s * t), exp(-0.5 * t * t));
                    for (ray, m) in p.optics.rays(lam) {
                        let one = sphere_among(
                            complex(m.re / host, m.im / host),
                            std::f64::consts::PI * d * host / lam,
                            4,
                            phi,
                        );
                        scattered += ray * weight / d * one.q_sca;
                        cosine += ray * weight / d * one.q_sca * one.g;
                    }
                }
                if phi == 0.0 {
                    alone = (scattered, cosine / scattered);
                }
                rows.push((phi, scattered / alone.0, cosine / scattered));
            }
            // What a paint film's scattering coefficient measures is the scattering that turns light round,
            // scattering x (1 - mean cosine). Its empirical form in paint films is V (1 - B V^(1/3)); B here from
            // the row at 0.2.
            let turning = |row: &(f64, f64, f64)| row.1 * (1.0 - row.2) / (1.0 - alone.1);
            let b = (1.0 - turning(&rows[4])) / 0.2f64.cbrt();
            table += &format!("\n   in a host of index {host}: mean cosine alone {:.3}; share V, scattering left, mean cosine, turning scattering left, and 1 - {b:.2} V^(1/3):", alone.1);
            for row in &rows[1..] {
                table += &format!(
                    "\n      {:4.2}  {:.3}  {:+.3}  {:.3}  {:.3}",
                    row.0,
                    row.1,
                    row.2,
                    turning(row),
                    1.0 - b * row.0.cbrt()
                );
            }
            assert!(
                (0.1..0.6).contains(&b),
                "the crowding constant of paint films is a few tenths: {b}"
            );
            assert!(
                rows.windows(2).all(|w| w[1].1 < w[0].1 + 1e-9),
                "more crowding, less scattering"
            );
        }
        eprintln!("rutile at 550 nm, crowded (hard spheres, Percus and Yevick):{table}");
    }

    #[test]
    fn gauss_and_legendres_points_integrate_polynomials_exactly() {
        for n in [1, 2, 5, 16, 40] {
            let (x, w) = gauss_legendre(n);
            assert!((w.iter().sum::<f64>() - 2.0).abs() < 1e-13);
            // x^(2n-2) integrates to 2 / (2n - 1)
            let power = 2 * n - 2;
            let got: f64 = x.iter().zip(&w).map(|(x, w)| w * x.powi(power as i32)).sum();
            assert!((got - 2.0 / (power + 1) as f64).abs() < 1e-13, "{n} points: {got}");
        }
    }
}

/// From a paste to what light meets.
mod optics {
    use super::python_text;
    use crate::library::{gum_arabic, hematite, rutile, water};
    use crate::optics::{population, Bands, Lit, Optics, Tables};
    use crate::Paste;
    use goo_core::Pool;

    #[test]
    fn the_substances_answer_light_as_the_pythons_do() {
        let Some(text) = python_text("python_optics.txt") else {
            return;
        };
        let (mut liquids, mut populations, mut worst, mut worst_absorbed) = (0, 0, 0.0f64, 0.0f64);
        for line in text.lines() {
            let word: Vec<&str> = line.split_whitespace().collect();
            let v: Vec<f64> = word[2..].iter().map(|x| x.parse().unwrap()).collect();
            match word[0] {
                "liq" => {
                    let l = if word[1] == "water" { water() } else { gum_arabic() };
                    let m = l.optics.rays(v[0])[0].1;
                    assert!(
                        (m.re - v[1]).abs() < 1e-13 && (m.im - v[2]).abs() < 1e-18,
                        "{line}: {m:?}"
                    );
                    liquids += 1;
                }
                "pop" => {
                    let p = if word[1] == "rutile" { rutile() } else { hematite() };
                    let (a, s, chi) = population(&p, v[1], v[0], 2, &[0.0]).remove(0);
                    worst = worst.max((s / v[3] - 1.0).abs()).max((chi[1] - v[4]).abs());
                    // absorption against the scattering it sits beside (rutile's is nothing but rounding)
                    worst_absorbed = worst_absorbed.max((a - v[2].max(0.0)).abs() / v[3]);
                    populations += 1;
                }
                _ => {}
            }
        }
        eprintln!("{liquids} indices of water and gum arabic the same as the Python's; {populations} coefficients of rutile and hematite in five hosts at eight wavelengths: scattering and mean cosine within {worst:.1e}, absorption within {worst_absorbed:.1e} of the scattering");
        assert!(liquids == 16 && populations == 80 && worst < 1e-9 && worst_absorbed < 1e-9);
    }

    #[test]
    fn the_tables_read_between_their_points_what_mie_gives_there() {
        let bands = Bands::visible();
        let pool = Pool::new(8);
        for p in [rutile(), hematite()] {
            let started = std::time::Instant::now();
            let table = Tables::of(&p, &bands, pool);
            let built = started.elapsed().as_secs_f64();
            let (mut worst_host, mut worst_share) = (0.0f64, 0.0f64);
            for band in [1, 6, 9, 14, 17] {
                for (host, share) in [
                    (1.005, 0.0),
                    (1.335, 0.1),
                    (1.495, 0.3),
                    (1.775, 0.5),
                    (1.34, 0.025),
                    (1.50, 0.075),
                    (1.50, 0.225),
                    (1.20, 0.475),
                ] {
                    let read = table.read(band, host, share);
                    // the same band means, worked directly
                    let samples = bands.samples(band);
                    let direct = samples
                        .iter()
                        .map(|lam| population(&p, *lam, host, 3, &[share]).remove(0))
                        .fold((0.0, 0.0, 0.0), |m, (a, s, chi)| {
                            (m.0 + a / 2.0, m.1 + s / 2.0, m.2 + s * chi[1] / 2.0)
                        });
                    let far = (read[1] / direct.1 - 1.0)
                        .abs()
                        .max((read[0] - direct.0).abs() / direct.1)
                        .max((read[2] - direct.2 / direct.1).abs());
                    // on the share's own grid points only the host is read between; elsewhere both
                    if (share * 20.0 + 1e-9).fract() < 1e-6 {
                        worst_host = worst_host.max(far);
                    } else {
                        worst_share = worst_share.max(far);
                    }
                }
            }
            eprintln!("{}: tables worked in {built:.2} s; read halfway between host indices, scattering, absorption and mean cosine are within {worst_host:.1e} of Mie worked there; halfway between shares too, within {worst_share:.1e}", p.name);
            // halfway between shares the reading is within about half a percent: far below what a colour of eight bits
            // can show
            assert!(worst_host < 3e-3 && worst_share < 1e-2);
        }
    }

    #[test]
    fn a_white_scatters_more_in_air_than_in_water_and_a_red_absorbs_the_blue() {
        let paste = Paste::of([water(), gum_arabic()], [rutile(), hematite()]);
        let optics = Optics::of(&paste, Bands::visible(), Pool::new(8));
        let h = 20e-6;
        let lit = |liquids: [f64; 2], particles: [f64; 2], band: usize| -> Lit<8> {
            optics.lit(&paste, band, &liquids, &particles).unwrap()
        };
        // rutile at a tenth by volume: wet in water; dry in gum arabic (bound: the gum fills the gaps); and underbound
        let green = 8; // 550 nm
        let (wet, bound, underbound) = (
            lit([0.85 * h, 0.05 * h], [0.1 * h, 0.0], green),
            lit([0.0, 0.3 * h], [0.1 * h, 0.0], green),
            lit([0.0, 0.01 * h], [0.1 * h, 0.0], green),
        );
        // scattering, for each metre of film; and for each metre of pigment the scattering that turns light round,
        // scattering x (1 - mean cosine), which is what makes a white hide
        let scattering = |l: &Lit<8>| l.paint.omega * l.tau / l.thickness;
        let turning = |l: &Lit<8>| scattering(l) * (1.0 - l.paint.chi[1]) * l.thickness / (0.1 * h);
        eprintln!(
            "rutile, a tenth of a 20 um film as laid, at 550 nm:\n   wet: host {:.3}, pigment fills {:.2} of the film, mean cosine {:+.3}, turning scattering {:.3e} per metre of pigment\n   dry and bound in gum: host {:.3}, fills {:.2} of a film {:.1} um thick, {:+.3}, {:.3e}\n   underbound: host {:.3} with air in its gaps, fills {:.2} of {:.1} um, {:+.3}, {:.3e}",
            wet.host, 0.1 * h / wet.thickness, wet.paint.chi[1], turning(&wet),
            bound.host, 0.1 * h / bound.thickness, bound.thickness * 1e6, bound.paint.chi[1], turning(&bound),
            underbound.host, 0.1 * h / underbound.thickness, underbound.thickness * 1e6, underbound.paint.chi[1], turning(&underbound)
        );
        assert!(wet.host > 1.33 && wet.host < 1.36 && (bound.host - 1.50).abs() < 0.01 && underbound.host < 1.1);
        // and it absorbs nothing that its liquid does not (its own extinction is not in the data)
        assert!(wet.paint.omega > 0.9999);
        // hematite: the share of extinction that is absorption falls from the blue to the red
        let (blue, red) = (
            lit([0.9 * h, 0.0], [0.0, 0.1 * h], 3),
            lit([0.9 * h, 0.0], [0.0, 0.1 * h], 16),
        );
        eprintln!(
            "hematite in water: at 450 nm it absorbs {:.2} of what it takes from a beam, at 710 nm {:.2}",
            1.0 - blue.paint.omega,
            1.0 - red.paint.omega
        );
        assert!(1.0 - blue.paint.omega > 3.0 * (1.0 - red.paint.omega));
        // a cell that holds nothing is not lit; moments are means of polynomials between -1 and 1
        assert!(optics.lit::<8>(&paste, green, &[0.0, 0.0], &[0.0, 0.0]).is_none());
        assert!(
            wet.paint.chi.iter().all(|c| c.abs() <= 1.0) && wet.paint.forward.abs() <= 1.0 && wet.paint.chi[0] == 1.0
        );
    }
}

/// Looking at paint.
mod look {
    use crate::library::{gum_arabic, hematite, rutile, water};
    use crate::look::Look;
    use crate::Paste;
    use goo_core::Pool;
    use goo_light::camera::{display, Camera};

    #[test]
    fn a_camera_sees_white_as_white_and_nothing_as_black() {
        let bands = crate::optics::Bands::visible();
        let camera = Camera::daylight(&bands.centres, &bands.widths);
        let white = camera.rgb(&[1.0; 18]);
        assert!(white.iter().all(|c| (c - 1.0).abs() < 1e-12), "{white:?}");
        assert!((camera.xyz(&[1.0; 18])[1] - 1.0).abs() < 1e-12);
        assert_eq!(camera.rgb(&[0.0; 18]), [0.0; 3]);
        assert_eq!(
            (display(1.0), display(0.0), display(0.5), display(2.0), display(-1.0)),
            (255, 0, 188, 255, 0)
        );
        // a reading only in the long bands is red, only in the short ones blue
        let red: Vec<f64> = (0..18).map(|b| if b >= 12 { 1.0 } else { 0.0 }).collect();
        let blue: Vec<f64> = (0..18).map(|b| if b <= 4 { 1.0 } else { 0.0 }).collect();
        let (r, b) = (camera.rgb(&red), camera.rgb(&blue));
        assert!(r[0] > r[1] && r[0] > r[2] && b[2] > b[0] && b[2] > b[1], "{r:?} {b:?}");
    }

    #[test]
    fn paint_has_the_colour_its_pigment_gives_it_and_changes_as_it_dries() {
        let paste = Paste::of([water(), gum_arabic()], [rutile(), hematite()]);
        let pool = Pool::new(8);
        let (four, one) = (
            Look::<2, 2, 5, 8>::new(&paste, 0.9, pool),
            Look::<2, 2, 2, 2>::new(&paste, 0.9, pool),
        );
        let shown = |rgb: [f64; 3]| format!("({:3}, {:3}, {:3})", display(rgb[0]), display(rgb[1]), display(rgb[2]));
        let h = 20e-6;
        // bare paper is its own grey
        let paper = four.colour(&paste, &[0.0, 0.0], &[0.0, 0.0]);
        assert!(paper.iter().all(|c| (c - 0.9).abs() < 1e-12));
        // a red earth wash: hematite at 3 % in water and gum, 20 um wet; then dried to its gum
        let wet = four.colour(&paste, &[0.91 * h, 0.06 * h], &[0.0, 0.03 * h]);
        let dry = four.colour(&paste, &[0.0, 0.06 * h], &[0.0, 0.03 * h]);
        assert!(
            wet[0] > wet[1] && wet[1] > wet[2] && dry[0] > dry[1] && dry[1] > dry[2],
            "a red earth is red: {wet:?} {dry:?}"
        );
        // a white: rutile at 20 % over the same paper, wet and dry
        let white_wet = four.colour(&paste, &[0.74 * h, 0.06 * h], &[0.2 * h, 0.0]);
        let white_dry = four.colour(&paste, &[0.0, 0.06 * h], &[0.2 * h, 0.0]);
        assert!(
            white_wet.iter().all(|c| *c > 0.6) && (white_wet[0] - white_wet[2]).abs() < 0.08,
            "a white is light and nearly neutral: {white_wet:?}"
        );
        // one diffuse direction against four, on the same cells
        let apart = |a: [f64; 3], b: [f64; 3]| (0..3).map(|k| (a[k] - b[k]).abs()).fold(0.0, f64::max);
        let one_wet = one.colour(&paste, &[0.91 * h, 0.06 * h], &[0.0, 0.03 * h]);
        eprintln!(
            "on paper of 0.9: a red earth wash wet {} and dry {}; a white wet {} and dry {}; the wet wash with one diffuse direction {} (linear values {:.3} apart at most)",
            shown(wet), shown(dry), shown(white_wet), shown(white_dry), shown(one_wet), apart(wet, one_wet)
        );
        let spectrum = four.spectrum(&paste, &[0.91 * h, 0.06 * h], &[0.0, 0.03 * h]);
        eprintln!(
            "the wet wash's reading by band, 390 to 730 nm: {}",
            spectrum.iter().map(|r| format!("{r:.2}")).collect::<Vec<_>>().join(" ")
        );
        assert!(
            spectrum[16] > 2.0 * spectrum[3],
            "it sends back the red and keeps the blue"
        );
        assert!(apart(wet, dry) > 0.005, "drying changes the colour");
    }
}

/// Paint under a lamp.
mod lamp {
    use crate::library::{gum_arabic, hematite, rutile, water};
    use crate::look::{Lighting, Look};
    use crate::Paste;
    use goo_core::Pool;
    use goo_light::boundary::{beckmann, fresnel};

    #[test]
    fn a_rough_surfaces_facets_are_all_accounted_for() {
        for alpha in [0.02f64, 0.07, 0.3, 0.5] {
            // the facets' normals, weighed by their cosine, cover the hemisphere once
            let steps = 400_000;
            let all: f64 = (0..steps)
                .map(|k| (k as f64 + 0.5) / steps as f64)
                .map(|c| 2.0 * std::f64::consts::PI * beckmann(c, alpha) * c / steps as f64)
                .sum();
            assert!((all - 1.0).abs() < 2e-3, "slope {alpha}: {all}");
        }
        assert_eq!(beckmann(-0.1, 0.3), 0.0);
    }

    #[test]
    fn a_lamp_shows_in_wet_paint_where_the_surface_stands_half_way_and_hardly_in_matte() {
        let paste = Paste::of([water(), gum_arabic()], [rutile(), hematite()]);
        let look = Look::<2, 2, 5, 8>::new(&paste, 0.9, Pool::new(8));
        let h = 20e-6;
        let level = [0.0, 0.0, 1.0];
        let degrees = |d: f64| d.to_radians();
        let wet = ([0.91 * h, 0.06 * h], [0.0, 0.03 * h]);
        // under the sky alone, from the steepest stream's own direction, it is the reading it had before
        let steepest = 0.9305681557970263f64; // the fourth of four directions
        let sky_only = Lighting::at((degrees(30.0), 0.0), 0.1, 1.0, (steepest.acos(), 0.0));
        let (before, now) = (
            look.spectrum(&paste, &wet.0, &wet.1),
            look.seen(&paste, &wet.0, &wet.1, level, &sky_only),
        );
        assert!(
            before.iter().zip(&now).all(|(a, b)| (a - b).abs() < 1e-12),
            "{before:?}\n{now:?}"
        );
        // lamp and camera 30 degrees either side of straight up: the surface stands half way, and the lamp is
        // seen in it; with the camera swung a quarter turn it is not, and nothing else changes
        let (radius, tilt) = (0.1, degrees(30.0));
        let mirror = Lighting::at((tilt, std::f64::consts::PI), radius, 0.0, (tilt, 0.0));
        let aside = Lighting::at(
            (tilt, std::f64::consts::PI),
            radius,
            0.0,
            (tilt, std::f64::consts::FRAC_PI_2),
        );
        let (in_it, out_of_it) = (
            look.seen(&paste, &wet.0, &wet.1, level, &mirror),
            look.seen(&paste, &wet.0, &wet.1, level, &aside),
        );
        let host = 1.342; // the wet film's index, near enough
        let expected = fresnel(host, tilt.cos()) / (radius * radius * tilt.cos() * tilt.cos());
        let seen = in_it[8] - out_of_it[8];
        assert!(
            (seen / expected - 1.0).abs() < 0.01,
            "the lamp's reflection reads {seen}, expected about {expected}"
        );
        assert!(
            out_of_it[8] < 0.1 && in_it[8] > 1.0,
            "a dark red wash, and a lamp brighter than white in it"
        );
        // tilting the surface toward the lamp, away from the camera's half-way: more body light, no reflection
        let toward_lamp = {
            let t = degrees(5.0);
            [-t.sin(), 0.0, t.cos()]
        };
        let tilted = look.seen(&paste, &wet.0, &wet.1, toward_lamp, &aside);
        assert!(
            tilted[16] > out_of_it[16],
            "a surface turned to the lamp takes more of its light"
        );
        // a white dried past its binder stands out of it: the same lamp hardly shows
        let chalk = ([0.0, 0.01 * h], [0.2 * h, 0.0]);
        let (matte_in, matte_out) = (
            look.seen(&paste, &chalk.0, &chalk.1, level, &mirror),
            look.seen(&paste, &chalk.0, &chalk.1, level, &aside),
        );
        let matte = matte_in[8] - matte_out[8];
        eprintln!(
            "lamp and camera 30 degrees either side, a lamp of radius 0.1: in wet paint its reflection reads {seen:.2} of a matte white ({expected:.2} by Fresnel and the lamp's size); in a white dried past its binder, {matte:.3}; out of the reflection the wet red reads {:.3} in the green and the dry white {:.3}",
            out_of_it[8], matte_out[8]
        );
        assert!(matte < 0.05 * seen && matte >= 0.0);
        // a lamp behind the surface gives it nothing
        let behind = Lighting {
            lamp: [0.0, 0.0, -1.0],
            ..aside
        };
        assert!(look
            .seen(&paste, &wet.0, &wet.1, level, &behind)
            .iter()
            .all(|r| *r == 0.0));
    }
}
