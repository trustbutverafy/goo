//! One cell of a real paste drying, against the Python world and against the law itself.

use crate::exchange::{step, Air};
use goo_law::kernels as k;

struct Scene {
    kt: f64,
    dt: f64,
    cl: [f64; 2],
    b: [[f64; 2]; 2],
    cp: [f64; 1],
    phim: [f64; 1],
    xe: [f64; 1],
    a: [f64; 1],
    pie: [f64; 1],
    air: Air,
    q: [f64; 3],
    python: Vec<Vec<f64>>,
}

fn scene(dt: &str) -> Option<Scene> {
    let path = format!("{}/../../out/law/python_dry_{dt}.txt", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path)
        .map_err(|_| eprintln!("skipped: no {path}"))
        .ok()?;
    let r: Vec<Vec<f64>> = text
        .lines()
        .map(|l| l.split_whitespace().map(|x| x.parse().unwrap()).collect())
        .collect();
    Some(Scene {
        kt: r[0][0],
        dt: r[0][1],
        cl: [r[1][0], r[1][1]],
        b: [[r[2][0], r[2][1]], [r[3][0], r[3][1]]],
        cp: [r[4][0]],
        phim: [r[5][0]],
        xe: [r[6][0]],
        a: [r[7][0]],
        pie: [r[8][0]],
        air: Air {
            rate: r[9][0],
            v_over_kt: r[9][1],
            activity: r[9][2],
        },
        q: [r[10][0], r[10][1], r[10][2]],
        python: r[11..].to_vec(),
    })
}

impl Scene {
    /// Water's side of the mixing law, everything else in the cell held.
    fn potential(&self, water: f64) -> (f64, f64, f64) {
        let (ql, qp) = ([water, self.q[1]], [self.q[2]]);
        let (f, mu, _) = k::paste_2_1(
            &ql, &qp, self.kt, &self.cl, &self.b, &self.cp, &self.phim, &self.xe, &self.a, &self.pie,
        );
        let (h, _) = k::paste_curvature_2_1(
            &ql,
            &qp,
            &[1.0, 0.0],
            &[0.0],
            self.kt,
            &self.cl,
            &self.b,
            &self.cp,
            &self.phim,
            &self.xe,
            &self.a,
            &self.pie,
        );
        (f, mu[0], h[0])
    }
    /// The water held after each of `steps` steps of dt, with what was booked.
    fn dry(&self, dt: f64, steps: usize) -> (Vec<f64>, f64, f64, f64, u32) {
        let (mut w, mut track, mut dissipated, mut numerical, mut least, mut evaluations) =
            (self.q[0], Vec::new(), 0.0, 0.0, f64::INFINITY, 0);
        for _ in 0..steps {
            let x = step(w, &self.air, dt, |q| self.potential(q));
            assert!(x.left.is_finite() && x.left < w, "left {} of {w}", x.left);
            w -= x.left;
            dissipated += x.dissipated;
            numerical += x.numerical;
            least = f64::min(least, x.numerical.min(x.dissipated));
            evaluations += x.evaluations;
            track.push(w);
        }
        (track, dissipated, numerical, least, evaluations)
    }
}

#[test]
fn a_cell_of_paste_dries_as_the_law_says_and_as_the_python_world_does() {
    for name in ["2", "10"] {
        let Some(s) = scene(name) else { return };
        let steps = s.python.len();
        let (ours, dissipated, numerical, least, evaluations) = s.dry(s.dt, steps);
        // the law itself, solved 400 times finer
        let fine = 400;
        let (reference, ..) = s.dry(s.dt / fine as f64, steps * fine);
        let truth = |n: usize| reference[(n + 1) * fine - 1];
        let (mut ours_worst, mut python_worst) = (0.0f64, 0.0f64);
        #[allow(clippy::needless_range_loop)] // n indexes three tracks side by side
        for n in 0..steps {
            ours_worst = ours_worst.max((ours[n] - truth(n)).abs() / s.q[0]);
            python_worst = python_worst.max((s.python[n][1] - truth(n)).abs() / s.q[0]);
        }
        let last = steps - 1;
        let python_dissipated: f64 = s.python.iter().map(|r| r[4]).sum();
        eprintln!(
            "dt {} s x {steps}: water {:.4} um -> ours {:.5}, Python {:.5}, the law {:.5} um; worst distance from the law, as a share of the water at the start: ours {:.1e}, Python {:.1e}",
            s.dt, s.q[0] * 1e6, ours[last] * 1e6, s.python[last][1] * 1e6, truth(last) * 1e6, ours_worst, python_worst
        );
        eprintln!(
            "    booked: dissipated {:.4e} J/m^2 (Python {:.4e}), the step's own share {:.3e}, least entry in any step {:.1e}; {:.1} evaluations of the potential a step",
            dissipated, python_dissipated, numerical, least, evaluations as f64 / steps as f64
        );
        assert!(
            least >= -1e-9 * dissipated.abs() / steps as f64,
            "an entry of the ledger was negative: {least:e}"
        );
        assert!(ours_worst < 0.02 && python_worst < 0.05);
        // the end is the equilibrium with the air: the film's activity of water is the air's
        let (_, mu, _) = s.potential(truth(last));
        let a = goo_law::real::exp(s.air.v_over_kt * mu);
        eprintln!(
            "    at the end the film's activity of water is {a:.6} against the air's {}",
            s.air.activity
        );
    }
}

mod diffusion {
    use crate::diffuse::{bernoulli, step};
    use goo_law::kernels as k;

    const H: f64 = 20e-6;
    const LENGTH: f64 = 0.016;
    const ROWS: f64 = 4.0; // the Python scenes have four identical rows

    struct Law {
        kt_c: [f64; 2],
        mobility: [f64; 2],
        b: f64,
    }

    /// A row of n cells with substance a at share 0.3 in the left half and absent from the right; run for `time`.
    /// Returns a's amounts, the energy released (J, for the Python's four rows), the least fall in a step, and how
    /// many steps were shortened.
    fn run(law: &Law, n: usize, dt: f64, time: f64) -> (Vec<f64>, f64, f64, usize) {
        let dx = LENGTH / n as f64;
        let mut q = [
            (0..n)
                .map(|i| if i < n / 2 { 0.3 * H } else { 0.0 })
                .collect::<Vec<f64>>(),
            Vec::new(),
        ];
        q[1] = q[0].iter().map(|a| H - a).collect();
        // the kernels want kT and c apart; give kT = 1 and c = kT c
        let b = [[0.0, law.b], [law.b, 0.0]];
        let (mut released, mut least, mut shortened) = (0.0, f64::INFINITY, 0);
        let total: f64 = q[0].iter().sum();
        for _ in 0..(time / dt).round() as usize {
            let d = step(
                &mut q,
                dx,
                dt,
                &law.kt_c,
                &law.mobility,
                |c| k::mixing_2(c, 1.0, &law.kt_c, &b).0,
                |c| k::mixing_rest_2(c, 1.0, &law.kt_c, &b),
            );
            released += d.dissipated * ROWS * (LENGTH / 64.0); // four rows, each a 64th of the length wide, whatever the grid
            least = f64::min(least, d.dissipated);
            shortened += (d.taken < 1.0) as usize;
        }
        assert!(
            q.iter().flatten().all(|x| x.is_finite() && *x >= 0.0),
            "an amount is negative or not finite"
        );
        assert!(
            ((q[0].iter().sum::<f64>() - total) / total).abs() < 1e-13,
            "matter was not conserved"
        );
        (q[0].clone(), released, least, shortened)
    }

    /// The profile on 64 cells that a much finer run gives: the law itself, cell by cell.
    fn the_law(law: &Law, time: f64) -> Vec<f64> {
        let (fine, ..) = run(law, 512, 2.0 / 64.0 / 4.0, time);
        fine.chunks(8).map(|c| c.iter().sum::<f64>() / 8.0).collect()
    }

    fn rms(p: &[f64], truth: &[f64]) -> f64 {
        ((24..40).map(|i| (p[i] - truth[i]).powi(2)).sum::<f64>() / 16.0).sqrt() / (0.3 * H)
    }

    fn python(dt: &str) -> Option<(Vec<f64>, Vec<f64>)> {
        let path = format!("{}/../../out/law/python_{dt}.txt", env!("CARGO_MANIFEST_DIR"));
        let text = std::fs::read_to_string(&path)
            .map_err(|_| eprintln!("skipped: no {path}"))
            .ok()?;
        let mut rows = text
            .lines()
            .map(|l| l.split_whitespace().map(|x| x.parse().unwrap()).collect::<Vec<f64>>());
        Some((rows.next()?, rows.next()?))
    }

    #[test]
    fn bernoullis_function_is_one_at_zero_and_joins_its_two_ends_smoothly() {
        assert_eq!(bernoulli(0.0), 1.0);
        for x in [1e-6, 1e-4, 1e-3, 0.5, 3.0, 40.0, 699.0, 800.0] {
            // B(-x) = B(x) + x, and both are positive
            assert!((bernoulli(-x) - bernoulli(x) - x).abs() <= 1e-12 * (1.0 + x), "{x}");
            assert!(bernoulli(x) >= 0.0 && bernoulli(-x) > 0.0);
        }
        assert!(
            (bernoulli(1e-4) - bernoulli(0.999_999e-4)).abs() < 1e-9,
            "the series meets the formula"
        );
    }

    #[test]
    fn two_equal_ideal_liquids_diffuse_as_the_exact_solution_says() {
        // the scene of spikes/entry.rs: D = mobility kT c = 1.35e-9 m^2/s, 40 s
        let law = Law {
            kt_c: [1.35e8, 1.35e8],
            mobility: [1e-17, 1e-17],
            b: 0.0,
        };
        let (a, released, least, shortened) = run(&law, 64, 2.0, 40.0);
        let truth = the_law(&law, 40.0);
        let e = rms(&a, &truth);
        eprintln!("equal ideal liquids: distance from the law over the front {e:.1e} of the film; released {released:.4e} J; least fall in a step {least:.1e}; steps shortened {shortened}");
        assert!(e < 1e-2 && least >= 0.0 && shortened == 0);
        assert!(
            (released - 2.61e-4).abs() < 0.02e-4,
            "the spike released 2.610e-4 J on this scene"
        );
    }

    #[test]
    fn unequal_interacting_liquids_enter_a_cell_that_has_none_and_track_the_law() {
        // the hard scene: a's molecules are three times b's, half as mobile, and the two repel (compare/diffuse_python.py)
        for steps in ["20", "100", "400"] {
            let Some((py, facts)) = python(&format!("diffuse_2_{steps}")) else {
                return;
            };
            let law = Law {
                kt_c: [facts[4], facts[5]],
                mobility: [facts[6], facts[7]],
                b: facts[8],
            };
            let time = facts[9] * facts[10];
            let (a, released, least, shortened) = run(&law, 64, facts[9], time);
            let (fine, fine_released, ..) = run(&law, 512, 2.0 / 64.0 / 4.0, time);
            let truth: Vec<f64> = fine.chunks(8).map(|c| c.iter().sum::<f64>() / 8.0).collect();
            let crossed = |p: &[f64]| p[32..].iter().sum::<f64>() / truth[32..].iter().sum::<f64>();
            // how far a has spread, in cells: where it is under one, no grid of this size resolves the front
            let reach = (law.mobility[0] * law.kt_c[0] * time).sqrt() / (LENGTH / 64.0);
            eprintln!(
                "after {time:4} s (a has spread {reach:.2} cells): distance from the law over the front, ours {:.1e}, Python {:.1e} of the film; a past the middle, ours {:.2}, Python {:.2} of the law's; released, ours {:.2}, Python {:.2} of the law's; least fall in a step {least:.1e}; steps shortened {shortened}",
                rms(&a, &truth), rms(&py, &truth), crossed(&a), crossed(&py), released / fine_released, facts[0] / fine_released
            );
            assert!(least >= 0.0 && shortened == 0);
            assert!(rms(&a, &truth) < 3e-2);
        }
    }
}

#[test]
fn a_panel_of_paste_drying_is_the_one_cell_in_every_cell_and_diffusion_has_nothing_to_do() {
    use crate::diffuse::{self, Given};
    use crate::exchange::step_panel;
    use crate::panel::Panel;
    use goo_core::Pool;
    let Some(s) = scene("2") else { return };
    // the Python's maps give water 2.5e-18 and rutile 2.7e-13 m^2/(Pa s) in this paste, and gum arabic none
    let law = Given {
        kt_c: [s.kt * s.cl[0], s.kt * s.cl[1]],
        mobility: [2.5e-18, 0.0],
        kt_cp: [s.kt * s.cp[0]],
        mobility_p: [2.7e-13],
        energy: |l: &[f64; 2], p: &[f64; 1]| {
            k::paste_2_1(l, p, s.kt, &s.cl, &s.b, &s.cp, &s.phim, &s.xe, &s.a, &s.pie).0
        },
        rest: |l: &[f64; 2]| k::mixing_rest_2(l, s.kt, &s.cl, &s.b),
        exchange: |p: &[f64; 1], liquid: f64| k::particles_1(p, liquid, s.kt, &s.cp, &s.phim, &s.xe, &s.a, &s.pie).1,
    };
    let potential = |cell: &[f64; 3], water: f64| {
        let (ql, qp) = ([water, cell[1]], [cell[2]]);
        let (f, mu, _) = k::paste_2_1(&ql, &qp, s.kt, &s.cl, &s.b, &s.cp, &s.phim, &s.xe, &s.a, &s.pie);
        let (h, _) = k::paste_curvature_2_1(
            &ql,
            &qp,
            &[1.0, 0.0],
            &[0.0],
            s.kt,
            &s.cl,
            &s.b,
            &s.cp,
            &s.phim,
            &s.xe,
            &s.a,
            &s.pie,
        );
        (f, mu[0], h[0])
    };
    // ragged over 2 x 2 tiles; one cell beside it, stepped alone
    let (width, height, dx, steps) = (70, 66, 0.25e-3, 300);
    let (track, cell_dissipated, ..) = s.dry(s.dt, steps);
    let mut results = Vec::new();
    for threads in [1, 8] {
        let pool = Pool::new(threads);
        let mut panel = Panel::<3>::from_fn(width, height, dx, |_, _| s.q);
        let (mut left, mut dissipated, mut moved) = (0.0, 0.0, 0.0f64);
        for water in track.iter() {
            let x = step_panel(&mut panel, 0, &s.air, s.dt, potential, pool);
            left += x.left;
            dissipated += x.dissipated;
            let (energy, _) = diffuse::stored(&panel, &law, pool);
            let (d, _) = diffuse::step_panel(&mut panel, energy, s.dt, &law, pool);
            moved = moved.max(d.dissipated.abs());
            assert!(
                panel.plane(0).iter().all(|w| w.to_bits() == water.to_bits()),
                "a cell of the panel is not the one cell"
            );
        }
        let area = (width * height) as f64 * dx * dx;
        assert!(
            moved == 0.0,
            "diffusion moved something in a film that is the same everywhere"
        );
        assert!(
            ((s.q[0] - track[steps - 1]) * area - left).abs() < 1e-12 * left,
            "the water that left is the water gone"
        );
        assert!((dissipated / area - cell_dissipated).abs() < 1e-11 * cell_dissipated);
        results.push((panel.digest(), left.to_bits(), dissipated.to_bits()));
    }
    assert_eq!(results[0], results[1], "the bits depend on the threads");
    eprintln!(
        "a panel of paste, {width} x {height} cells: every cell is the one cell to the bit through {steps} steps ({:.4} um of water left of {:.1}); diffusion moved nothing",
        track[steps - 1] * 1e6,
        s.q[0] * 1e6
    );
}

/// Liquids diffusing over a panel of tiles.
mod panel {
    use crate::diffuse::{step, step_panel, stored, Given, Liquids};
    use crate::panel::{Panel, TILE};
    use goo_core::Pool;
    use goo_law::kernels as k;

    const H: f64 = 20e-6;
    const DX: f64 = 0.016 / 64.0;

    type Energy = Box<dyn Fn(&[f64; 2]) -> f64 + Sync>;
    type Rest = Box<dyn Fn(&[f64; 2]) -> [f64; 2] + Sync>;

    fn liquids(kt_c: [f64; 2], mobility: [f64; 2], b: f64) -> Liquids<2, Energy, Rest> {
        let b = [[0.0, b], [b, 0.0]];
        Liquids {
            kt_c,
            mobility,
            energy: Box::new(move |c| k::mixing_2(c, 1.0, &kt_c, &b).0),
            rest: Box::new(move |c| k::mixing_rest_2(c, 1.0, &kt_c, &b)),
        }
    }
    /// Equal molecules and mobilities, no interaction: Fick's law, D = 1.35e-9 m^2/s.
    fn ideal() -> Liquids<2, Energy, Rest> {
        liquids([1.35e8, 1.35e8], [1e-17, 1e-17], 0.0)
    }
    /// a's molecules three times b's, half as mobile, and the two repel (the scene of compare/diffuse_python.py).
    fn unequal() -> Liquids<2, Energy, Rest> {
        liquids([4.2e7, 1.35e8], [5e-18, 1e-17], 1.46e8)
    }
    /// A film `H` thick of b with a at `share(x, y)` in it.
    fn film(width: usize, height: usize, share: impl Fn(usize, usize) -> f64) -> Panel<2> {
        Panel::from_fn(width, height, DX, |x, y| [share(x, y) * H, (1.0 - share(x, y)) * H])
    }
    fn run(panel: &mut Panel<2>, law: &Liquids<2, Energy, Rest>, steps: usize, pool: Pool) -> (f64, f64, usize) {
        run_paste(panel, &law.alone(), 2.0, steps, pool)
    }
    /// Steps a panel of a paste; returns the energy released, the least fall in a step, and the steps shortened.
    fn run_paste<const P: usize, const NL: usize, const NP: usize, E, R, X>(
        panel: &mut Panel<P>,
        law: &Given<NL, NP, E, R, X>,
        dt: f64,
        steps: usize,
        pool: Pool,
    ) -> (f64, f64, usize)
    where
        E: Fn(&[f64; NL], &[f64; NP]) -> f64 + Sync,
        R: Fn(&[f64; NL]) -> [f64; NL] + Sync,
        X: Fn(&[f64; NP], f64) -> [f64; NP] + Sync,
    {
        let (mut energy, size) = stored(panel, law, pool);
        let (start, mut least, mut shortened) = (energy, f64::INFINITY, 0);
        for _ in 0..steps {
            let (d, after) = step_panel(panel, energy, dt, law, pool);
            energy = after;
            least = least.min(d.dissipated);
            shortened += (d.taken < 1.0) as usize;
        }
        assert!(
            least >= -64.0 * f64::EPSILON * size,
            "the stored energy rose by {:e}",
            -least
        );
        (start - energy, least, shortened)
    }

    #[test]
    fn a_panel_that_does_not_vary_down_its_height_is_its_rows_to_the_bit() {
        // ragged: three tiles across and two down, the last of each partly beyond the panel's edge
        let (width, height) = (2 * TILE + 9, TILE + 31);
        let law = unequal();
        let mut panel = film(width, height, |x, _| if x < 70 { 0.3 } else { 0.0 });
        let mut row = [
            (0..width)
                .map(|x| if x < 70 { 0.3 * H } else { 0.0 })
                .collect::<Vec<f64>>(),
            Vec::new(),
        ];
        row[1] = (0..width).map(|x| if x < 70 { 0.7 * H } else { H }).collect();
        run(&mut panel, &law, 30, Pool::new(4));
        for _ in 0..30 {
            step(&mut row, DX, 2.0, &law.kt_c, &law.mobility, &law.energy, &law.rest);
        }
        for (i, liquid) in row.iter().enumerate() {
            let plane = panel.plane(i);
            for (y, line) in plane.chunks(width).enumerate() {
                let same = line.iter().zip(liquid).all(|(p, r)| p.to_bits() == r.to_bits());
                assert!(same, "liquid {i}, row {y} of the panel is not the row");
            }
        }
        assert!(
            row[0][75] > 0.0,
            "the liquid did cross a tile's edge and enter cells that had none"
        );
    }

    #[test]
    fn the_bits_do_not_depend_on_the_threads_and_a_fork_shares_what_did_not_change() {
        // a round drop of a; and a strip of bare ground down the right-hand side, which is two tiles
        let (width, height) = (3 * TILE, 2 * TILE - 20);
        let start = Panel::<2>::from_fn(width, height, DX, |x, y| {
            let r2 = (x as f64 - 70.0).powi(2) + (y as f64 - 60.0).powi(2);
            let a = if r2 < 144.0 { 0.3 } else { 0.0 };
            if x < 2 * TILE {
                [a * H, (1.0 - a) * H]
            } else {
                [0.0, 0.0]
            }
        });
        let law = unequal();
        let untouched = start.digest();
        let mut results = Vec::new();
        for threads in [1, 3, 8] {
            let mut p = start.clone();
            assert_eq!(p.shared_with(&start), 6, "a fork is the same tiles");
            let (released, least, shortened) = run(&mut p, &law, 25, Pool::new(threads));
            results.push((p.digest(), released.to_bits(), least.to_bits(), shortened));
            assert_eq!(
                p.shared_with(&start),
                2,
                "bare ground is the same tiles after a step; the rest are new"
            );
            for i in 0..2 {
                assert!(
                    p.plane(i).iter().all(|x| x.is_finite() && *x >= 0.0),
                    "an amount is negative or not finite"
                );
                let (was, is) = (start.total(i), p.total(i));
                assert!(
                    ((is - was) / was).abs() < 1e-13,
                    "liquid {i} was not conserved: {was:e} -> {is:e}"
                );
            }
            assert!(
                p.plane(0)[60 * width + 2 * TILE..61 * width].iter().all(|x| *x == 0.0),
                "bare ground stayed bare"
            );
            assert!(released > 0.0 && shortened == 0);
        }
        assert!(results.iter().all(|r| *r == results[0]), "{results:x?}");
        assert_eq!(start.digest(), untouched, "the panel forked from was not touched");
    }

    #[test]
    fn a_square_of_one_ideal_liquid_in_another_spreads_as_the_law_says() {
        // for equal ideal liquids the share obeys the heat equation, whose solution for a square is the product
        // of the solutions for a strip each way; the strip's is taken from the row on a grid eight times finer
        let (n, steps) = (2 * TILE, 20);
        let inside = |x: usize| (48..80).contains(&x);
        let law = ideal();
        let mut panel = film(n, n, |x, y| if inside(x) && inside(y) { 0.3 } else { 0.0 });
        let (released, _, shortened) = run(&mut panel, &law, steps, Pool::new(8));
        let mut fine = [
            (0..8 * n)
                .map(|x| if inside(x / 8) { H } else { 0.0 })
                .collect::<Vec<f64>>(),
            Vec::new(),
        ];
        fine[1] = fine[0].iter().map(|a| H - a).collect();
        for _ in 0..steps * 256 {
            step(
                &mut fine,
                DX / 8.0,
                2.0 / 256.0,
                &law.kt_c,
                &law.mobility,
                &law.energy,
                &law.rest,
            );
        }
        let strip: Vec<f64> = fine[0].chunks(8).map(|c| c.iter().sum::<f64>() / 8.0 / H).collect();
        let a = panel.plane(0);
        let (mut sum, mut worst, mut cells) = (0.0f64, 0.0f64, 0);
        for y in 40..88 {
            for x in 40..88 {
                let e = (a[y * n + x] / H - 0.3 * strip[x] * strip[y]) / 0.3;
                sum += e * e;
                worst = worst.max(e.abs());
                cells += 1;
            }
        }
        let rms = (sum / cells as f64).sqrt();
        // the corner cell of the square, which loses to two sides at once
        let corner = (a[48 * n + 48] / H, 0.3 * strip[48] * strip[48]);
        eprintln!(
            "a square of an ideal liquid after {} s: distance from the law {rms:.1e} of the square's share (worst cell {worst:.1e}); its corner cell {:.4} against the law's {:.4}; released {released:.4e} J; steps shortened {shortened}",
            2 * steps, corner.0, corner.1
        );
        // the worst cell is on the square's edge, where after 40 s the front is still under a cell wide
        assert!(rms < 1e-2 && worst < 4e-2 && shortened == 0);
    }

    #[test]
    fn a_round_drop_stays_round() {
        // a smooth round drop of a, under the unequal law; cells at the same distance from its centre along the
        // grid and across it (3-4-5 and its like) must go on holding the same
        let (n, centre) = (2 * TILE, 64isize);
        let law = unequal();
        let mut panel = film(n, n, |x, y| {
            let r2 = (x as f64 - centre as f64).powi(2) + (y as f64 - centre as f64).powi(2);
            0.3 * (-r2 / 72.0).exp()
        });
        let pairs = [
            ((5, 0), (3, 4)),
            ((10, 0), (6, 8)),
            ((13, 0), (5, 12)),
            ((15, 0), (9, 12)),
            ((17, 0), (8, 15)),
            ((20, 0), (12, 16)),
            ((25, 0), (7, 24)),
        ];
        let unround = |p: &Panel<2>| {
            let a = p.plane(0);
            let at = |(x, y): (isize, isize)| a[((centre + y) * n as isize + centre + x) as usize] / (0.3 * H);
            pairs
                .iter()
                .map(|(along, across)| (at(*along) - at(*across)).abs())
                .fold(0.0, f64::max)
        };
        let before = unround(&panel);
        let a0 = panel.plane(0)[(centre * n as isize + centre) as usize];
        run(&mut panel, &law, 200, Pool::new(8));
        let a1 = panel.plane(0)[(centre * n as isize + centre) as usize];
        let after = unround(&panel);
        eprintln!(
            "a round drop after 400 s (its middle fell from {:.3} to {:.3} of the film): cells equally far along the grid and across it differ by {after:.1e} of the drop's share at most (at the start {before:.1e})",
            a0 / H, a1 / H
        );
        assert!(before < 1e-12 && after < 2e-4);
    }

    // ---- particles: a 0.3 um sphere (kT c = 0.2865 Pa, mobility d^2 / 18 eta = 5e-12 m^2/(Pa s)) ----

    const KT_CP: f64 = 0.2865;
    type PasteEnergy<const NL: usize> = Box<dyn Fn(&[f64; NL], &[f64; 1]) -> f64 + Sync>;
    type Exchange = Box<dyn Fn(&[f64; 1], f64) -> [f64; 1] + Sync>;
    type OneRest = Box<dyn Fn(&[f64; 1]) -> [f64; 1] + Sync>;

    /// The particles' law at kT = 1: its energy and the rest of its exchange potential.
    fn particles(qp: &[f64; 1], liquid: f64) -> (f64, [f64; 1]) {
        k::particles_1(qp, liquid, 1.0, &[KT_CP], &[0.64], &[0.6], &[0.0], &[0.0])
    }
    /// The unequal liquids with particles in them.
    fn paste(mobility_p: f64) -> Given<2, 1, PasteEnergy<2>, Rest, Exchange> {
        let liquids = unequal();
        let (kt_c, b) = (liquids.kt_c, [[0.0, 1.46e8], [1.46e8, 0.0]]);
        Given {
            kt_c,
            mobility: liquids.mobility,
            kt_cp: [KT_CP],
            mobility_p: [mobility_p],
            energy: Box::new(move |l, p| k::mixing_2(l, 1.0, &kt_c, &b).0 + particles(p, l[0] + l[1]).0),
            rest: liquids.rest,
            exchange: Box::new(|p, liquid| particles(p, liquid).1),
        }
    }
    /// A film `H` thick: particles at share `x` of everything, liquid a at share `y` of the liquids.
    fn cell(x: f64, y: f64) -> [f64; 3] {
        let l = (1.0 - x) * H;
        [y * l, (1.0 - y) * l, x * H]
    }

    #[test]
    fn a_ripple_of_particles_in_one_liquid_decays_at_the_collective_diffusivity() {
        // one liquid: the rule is then the Python's pair rule, and the law's rate is D_c k^2 with
        // D_c = mobility x share x de/dshare (Stokes-Einstein when dilute)
        let law: Given<1, 1, PasteEnergy<1>, OneRest, Exchange> = Given {
            kt_c: [1.35e8],
            mobility: [1e-17],
            kt_cp: [KT_CP],
            mobility_p: [5e-12],
            energy: Box::new(|l, p| k::mixing_1(l, 1.0, &[1.35e8], &[[0.0]]).0 + particles(p, l[0]).0),
            rest: Box::new(|l| k::mixing_rest_1(l, 1.0, &[1.35e8], &[[0.0]])),
            exchange: Box::new(|p, liquid| particles(p, liquid).1),
        };
        let wave = std::f64::consts::PI * 8.0 / (64.0 * DX);
        for (share, least, most) in [(0.01, 0.98, 1.0), (0.2, 0.99, 1.01)] {
            let e = |x: f64| KT_CP * x.ln() + particles(&[x * H], (1.0 - x) * H).1[0];
            let d = 1e-6 * share;
            let d_c = 5e-12 * share * (e(share + d) - e(share - d)) / (2.0 * d);
            let ripple = |x: usize| (wave * (x as f64 + 0.5) * DX).cos();
            let mut panel = Panel::<2>::from_fn(64, 8, DX, |x, _| {
                let s = share * (1.0 + 0.1 * ripple(x));
                [(1.0 - s) * H, s * H]
            });
            let height = |p: &Panel<2>| {
                p.plane(1)[..64]
                    .iter()
                    .enumerate()
                    .map(|(x, q)| (q / H - share) * ripple(x))
                    .sum::<f64>()
            };
            let before = height(&panel);
            let (_, _, shortened) = run_paste(&mut panel, &law, 2000.0, 150, Pool::new(2));
            let rate = -(height(&panel) / before).ln() / 3e5;
            eprintln!(
                "particles at a share of {share}: a ripple 16 cells long decays at {:.3} of D_c k^2 (D_c = {:.2} of Stokes-Einstein); steps shortened {shortened}",
                rate / (d_c * wave * wave),
                d_c / (5e-12 * KT_CP)
            );
            assert!((least..most).contains(&(rate / (d_c * wave * wave))) && shortened == 0);
        }
    }

    #[test]
    fn where_two_liquids_meet_the_particles_in_them_stay_where_they_are() {
        // the liquids' step lies a few cells off a tile's edge; the particles are spread evenly
        let (width, height) = (2 * TILE, 24);
        let mut panel = Panel::<3>::from_fn(width, height, DX, |x, _| cell(0.05, if x < 70 { 0.3 } else { 0.0 }));
        let start = panel.plane(2);
        let a_before = panel.plane(0)[75];
        let (released, _, shortened) = run_paste(&mut panel, &paste(5e-12), 2.0, 400, Pool::new(4));
        let moved = panel
            .plane(2)
            .iter()
            .zip(&start)
            .map(|(now, was)| (now / was - 1.0).abs())
            .fold(0.0, f64::max);
        eprintln!("particles spread evenly where two liquids meet, 800 s: a cell's particles changed by {moved:.1e} of their amount at most; released {released:.4e} J; steps shortened {shortened}");
        assert!(panel.plane(0)[75] > a_before, "the liquids did interdiffuse");
        assert!(moved < 1e-12 && shortened == 0);
    }

    #[test]
    fn particles_spread_the_same_whether_the_liquids_are_meeting_there_or_already_mixed() {
        // a thousand times the sphere's mobility, so that the particles spread a few cells in the test's 600 s
        let law = paste(5e-9);
        let step_in = |x: usize| if x < 32 { 0.1 } else { 0.0 };
        let mut meeting = Panel::<3>::from_fn(64, 4, DX, |x, _| cell(step_in(x), if x < 32 { 0.3 } else { 0.0 }));
        // the same particles in liquids already at the composition they will come to
        let mean = meeting.total(0) / (meeting.total(0) + meeting.total(1));
        let mut mixed = Panel::<3>::from_fn(64, 4, DX, |x, _| cell(step_in(x), mean));
        let a = run_paste(&mut meeting, &law, 2.0, 300, Pool::new(1));
        let b = run_paste(&mut mixed, &law, 2.0, 300, Pool::new(1));
        let (pa, pb) = (meeting.plane(2), mixed.plane(2));
        let past = |p: &[f64]| p[32..64].iter().sum::<f64>() / (0.1 * H);
        let apart = (pa
            .iter()
            .zip(&pb)
            .map(|(x, y)| ((x - y) / (0.1 * H)).powi(2))
            .sum::<f64>()
            / pa.len() as f64)
            .sqrt();
        eprintln!(
            "a step in the particles after 600 s: {:.3} cells' worth past the middle where the liquids met, {:.3} in liquids already mixed; the two profiles {apart:.1e} of the step apart; steps shortened {} and {}",
            past(&pa), past(&pb), a.2, b.2
        );
        assert!(past(&pa) > 1.0, "the particles did spread, into cells that had none");
        assert!(apart < 1e-10 && a.2 == 0 && b.2 == 0);
    }

    /// A cell of two liquids, 20 um thick, as a face reads it.
    fn side(shares: [f64; 2], rest: [f64; 2], mobility: [f64; 2]) -> crate::diffuse::Side<f64, 2, 0> {
        crate::diffuse::Side {
            solution: 20e-6,
            h: 20e-6,
            within: shares,
            ln_within: shares.map(|x| if x > 0.0 { x.ln() } else { 0.0 }),
            rest,
            mobility,
            of_all: [],
            exchange: [],
            mobility_p: [],
        }
    }

    #[test]
    fn a_face_that_nothing_can_cross_carries_nothing_and_a_face_between_far_activities_carries_a_number() {
        use crate::diffuse::face;
        let kt_c = [1.4e4, 1.35e8];
        // one side cannot move anything (a glass): the two half cells are in series, so nothing crosses
        let (still, moving) = ([0.0, 0.0], [1e-15, 8e-18]);
        let (l, r) = (side([0.3, 0.7], [0.0; 2], moving), side([0.1, 0.9], [0.0; 2], still));
        assert_eq!(face(&l, &r, 1.0 / DX, &kt_c, &[]).0, [0.0, 0.0]);
        // a binder's kT c is small beside its interactions: the two sides' activity coefficients may differ by
        // e^4000, either way, and the fluxes are still numbers that add to nothing
        for far in [-6e7, -1e6, 1e6, 6e7] {
            let (l, r) = (side([0.3, 0.7], [0.0; 2], moving), side([0.1, 0.9], [far, 0.0], moving));
            let f = face(&l, &r, 1.0 / DX, &kt_c, &[]).0;
            assert!(
                f[0].is_finite() && f[1].is_finite() && (f[0] + f[1]).abs() <= 1e-12 * f[0].abs(),
                "{far}: {f:?}"
            );
            // which way the binder goes is decided by its potential's fall less the other liquid's, since the two
            // must change places: the other's is kT c ln(0.9 / 0.7) here
            let relative = (far + kt_c[0] * (0.1f64 / 0.3).ln()) - kt_c[1] * (0.9f64 / 0.7).ln();
            assert!(
                f[0] * relative <= 0.0,
                "the binder goes down its potential relative to the other's: {far}: {f:?}"
            );
        }
        // a substance that one side has none of, or neither side has: numbers still
        for (a, b) in [(0.0, 0.2), (0.2, 0.0), (0.0, 0.0)] {
            let f = face(
                &side([a, 1.0 - a], [0.0; 2], moving),
                &side([b, 1.0 - b], [3e3, -2e5], moving),
                1.0 / DX,
                &kt_c,
                &[],
            )
            .0;
            assert!(f.iter().all(|x| x.is_finite()), "{a} | {b}: {f:?}");
            assert!(
                (a > 0.0 || b > 0.0) || f == [0.0, 0.0],
                "with none of the binder on either side and one liquid left, nothing moves: {f:?}"
            );
        }
    }

    #[test]
    fn a_tiles_faces_give_the_same_bits_one_cell_at_a_time_and_several() {
        use crate::diffuse::{tile_step_in, Best};
        use goo_law::real::{Lanes, Pack};
        // a paste with everything in it: two liquids meeting, particles in a blob with none elsewhere, bare ground
        // down one side, and a mobility that is nothing in part of the panel
        let mut law = paste(5e-9);
        law.mobility = [5e-18, 1e-17];
        let near =
            |x: usize, y: usize, cx: f64, cy: f64, r: f64| (x as f64 - cx).powi(2) + (y as f64 - cy).powi(2) < r * r;
        let panel = Panel::<3>::from_fn(2 * TILE, TILE + 20, DX, |x, y| {
            if x > 110 {
                [0.0; 3]
            } else {
                cell(
                    if near(x, y, 60.0, 40.0, 14.0) { 0.2 } else { 0.0 },
                    if near(x, y, 70.0, 50.0, 20.0) { 0.3 } else { 0.0 },
                )
            }
        });
        for k in 0..panel.tiles().len() {
            let one = tile_step_in::<f64, 3, 2, 1>(&panel, k, 2.0, &law);
            let bits = |t: &(std::sync::Arc<crate::panel::Tile<3>>, f64, f64)| {
                (
                    (0..3)
                        .flat_map(|i| t.0.plane(i).iter().map(|q| q.to_bits()))
                        .collect::<Vec<u64>>(),
                    t.1.to_bits(),
                    t.2.to_bits(),
                )
            };
            assert!(
                bits(&one) == bits(&tile_step_in::<Lanes<4>, 3, 2, 1>(&panel, k, 2.0, &law)),
                "tile {k}: four at a time (arrays) is not one at a time"
            );
            assert!(
                bits(&one) == bits(&tile_step_in::<Lanes<3>, 3, 2, 1>(&panel, k, 2.0, &law)),
                "tile {k}: three at a time is not one at a time"
            );
            assert!(
                bits(&one) == bits(&tile_step_in::<Best, 3, 2, 1>(&panel, k, 2.0, &law)),
                "tile {k}: the build's best is not one at a time"
            );
        }
        eprintln!(
            "the panel's faces: the same bits one cell at a time, three, four, and the build's best ({} at a time)",
            Best::CELLS
        );
    }

    #[test]
    fn a_cell_that_gives_all_it_holds_is_left_with_nothing_less_than_nothing() {
        // particles a million times too mobile: at the step's edge the solution they displace is more than a cell
        // holds, every step, so the guard on what a cell may give is what decides the amounts there
        let law = paste(5e-6);
        let mut panel = Panel::<3>::from_fn(TILE + 8, 12, DX, |x, y| {
            cell(
                if (x + y / 3) % 9 < 4 { 0.3 } else { 0.0 },
                if x % 5 < 2 { 0.3 } else { 0.0 },
            )
        });
        let start: [f64; 3] = std::array::from_fn(|i| panel.total(i));
        let (mut energy, _) = stored(&panel, &law, Pool::new(2));
        let mut least = f64::INFINITY;
        for _ in 0..200 {
            energy = step_panel(&mut panel, energy, 2.0, &law, Pool::new(2)).1;
            for i in 0..3 {
                least = panel.plane(i).iter().fold(least, |m, q| m.min(*q));
            }
        }
        for (i, was) in start.iter().enumerate() {
            assert!(
                (panel.total(i) / was - 1.0).abs() < 1e-12,
                "substance {i} was not conserved"
            );
        }
        assert!(least >= 0.0, "an amount went below nothing: {least:e}");
    }

    #[test]
    fn a_paste_keeps_its_bits_on_any_threads_and_every_substance() {
        // a drop of liquid a, and a blob of particles off to one side of it, across the tiles' edges
        let (width, height) = (2 * TILE + 20, TILE + 40);
        let near =
            |x: usize, y: usize, cx: f64, cy: f64, r: f64| (x as f64 - cx).powi(2) + (y as f64 - cy).powi(2) < r * r;
        let start = Panel::<3>::from_fn(width, height, DX, |x, y| {
            cell(
                if near(x, y, 80.0, 60.0, 14.0) { 0.2 } else { 0.01 },
                if near(x, y, 60.0, 66.0, 16.0) { 0.3 } else { 0.0 },
            )
        });
        let law = paste(5e-9);
        let mut results = Vec::new();
        for threads in [1, 3, 8] {
            let mut p = start.clone();
            let (released, least, shortened) = run_paste(&mut p, &law, 2.0, 25, Pool::new(threads));
            results.push((p.digest(), released.to_bits(), least.to_bits(), shortened));
            for i in 0..3 {
                assert!(
                    p.plane(i).iter().all(|x| x.is_finite() && *x >= 0.0),
                    "an amount is negative or not finite"
                );
                let (was, is) = (start.total(i), p.total(i));
                assert!(
                    ((is - was) / was).abs() < 1e-13,
                    "substance {i} was not conserved: {was:e} -> {is:e}"
                );
            }
            assert!(released > 0.0 && shortened == 0);
        }
        assert!(results.iter().all(|r| *r == results[0]), "{results:x?}");
    }
}
