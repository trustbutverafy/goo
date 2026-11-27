//! The scenes the window can show: each owns a little world of the core's and steps it.

use goo_core::Pool;
use goo_law::kernels as k;
use goo_substance::look::{Lighting, Look};
use goo_substance::{library, Paste};
use goo_world::diffuse::Given;
use goo_world::panel::Panel;
use goo_world::{diffuse, exchange};

/// Two liquids in a row of cells, a at share 0.3 in the left half and absent from the right; beside it the same
/// law on a grid eight times finer, which stands for the law itself.
pub struct Meeting {
    pub name: &'static str,
    pub about: &'static str,
    kt_c: [f64; 2],
    mobility: [f64; 2],
    b: [[f64; 2]; 2],
    pub coarse: [Vec<f64>; 2],
    fine: [Vec<f64>; 2],
    pub time: f64,
    pub released: f64,
    pub shortened: usize,
}

pub const CELLS: usize = 64;
/// How many steps the drying scene takes: 600 s, by which the film is at the air's activity.
pub const DRYING_STEPS: usize = 300;
const FINER: usize = 8;
const LENGTH: f64 = 0.016;
pub const FILM: f64 = 20e-6;
const DT: f64 = 2.0;

fn row(n: usize) -> [Vec<f64>; 2] {
    let a: Vec<f64> = (0..n).map(|i| if i < n / 2 { 0.3 * FILM } else { 0.0 }).collect();
    let b = a.iter().map(|a| FILM - a).collect();
    [a, b]
}

impl Meeting {
    pub fn ideal() -> Meeting {
        Meeting::new(
            "two equal liquids meet",
            "ideal mixing, equal molecules and mobilities: Fick's law",
            [1.35e8, 1.35e8],
            [1e-17, 1e-17],
            0.0,
        )
    }
    pub fn unequal() -> Meeting {
        Meeting::new(
            "unequal liquids that repel",
            "a's molecules are three times b's and half as mobile; the pair repels",
            [4.2e7, 1.35e8],
            [5e-18, 1e-17],
            1.46e8,
        )
    }
    fn new(name: &'static str, about: &'static str, kt_c: [f64; 2], mobility: [f64; 2], b: f64) -> Meeting {
        Meeting {
            name,
            about,
            kt_c,
            mobility,
            b: [[0.0, b], [b, 0.0]],
            coarse: row(CELLS),
            fine: row(CELLS * FINER),
            time: 0.0,
            released: 0.0,
            shortened: 0,
        }
    }
    /// One step of the coarse row, and the fine row brought to the same time.
    pub fn step(&mut self) {
        let (kt_c, mobility, b) = (self.kt_c, self.mobility, self.b);
        let energy = |c: &[f64; 2]| k::mixing_2(c, 1.0, &kt_c, &b).0;
        let rest = |c: &[f64; 2]| k::mixing_rest_2(c, 1.0, &kt_c, &b);
        let d = diffuse::step(
            &mut self.coarse,
            LENGTH / CELLS as f64,
            DT,
            &kt_c,
            &mobility,
            energy,
            rest,
        );
        self.released += d.dissipated;
        self.shortened += (d.taken < 1.0) as usize;
        let sub = FINER * FINER * 4;
        for _ in 0..sub {
            diffuse::step(
                &mut self.fine,
                LENGTH / (CELLS * FINER) as f64,
                DT / sub as f64,
                &kt_c,
                &mobility,
                energy,
                rest,
            );
        }
        self.time += DT;
    }
    /// The law's amount of a in each coarse cell.
    pub fn law(&self) -> Vec<f64> {
        self.fine[0]
            .chunks(FINER)
            .map(|c| c.iter().sum::<f64>() / FINER as f64)
            .collect()
    }
    /// How many cells a has spread, by its own diffusivity.
    pub fn reach(&self) -> f64 {
        (self.mobility[0] * self.kt_c[0] * self.time).sqrt() / (LENGTH / CELLS as f64)
    }
    /// Our step's distance from the law over the front, as a share of the film's a.
    pub fn distance(&self) -> f64 {
        let law = self.law();
        ((24..40).map(|i| (self.coarse[0][i] - law[i]).powi(2)).sum::<f64>() / 16.0).sqrt() / (0.3 * FILM)
    }
}

/// One cell of the bench paste (water, gum arabic and rutile, from goo's substance library) drying under air at
/// 50 % humidity beyond 5 mm of still air.
pub struct Drying {
    paste: Paste<2, 1>,
    air: exchange::Air,
    rest: [f64; 2], // gum arabic and rutile, which stay
    pub start: f64,
    pub water: Vec<f64>,
    pub time: f64,
    pub dissipated: f64,
    pub numerical: f64,
}

/// The bench paste as it is laid: water, gum arabic and rutile in a film 30 um thick (m of each).
const LAID: [f64; 3] = [18e-6, 1.5e-6, 10.5e-6];

fn bench_paste() -> (Paste<2, 1>, exchange::Air) {
    let paste = Paste::of([library::water(), library::gum_arabic()], [library::rutile()]);
    let air = paste.air(0, 0.5, 5e-3).expect("water evaporates");
    (paste, air)
}

impl Drying {
    pub fn new() -> Drying {
        let (paste, air) = bench_paste();
        Drying {
            paste,
            air,
            rest: [LAID[1], LAID[2]],
            start: LAID[0],
            water: vec![LAID[0]],
            time: 0.0,
            dissipated: 0.0,
            numerical: 0.0,
        }
    }
    fn potential(&self, water: f64) -> (f64, f64, f64) {
        self.paste.potential(0, &[water, self.rest[0]], &[self.rest[1]])
    }
    pub fn step(&mut self) {
        let w = *self.water.last().unwrap();
        let x = exchange::step(w, &self.air, DT, |q| self.potential(q));
        self.water.push(w - x.left);
        self.dissipated += x.dissipated;
        self.numerical += x.numerical;
        self.time += DT;
    }
    /// The film's activity of water now, and the air's.
    pub fn activities(&self) -> (f64, f64) {
        let (_, mu, _) = self.potential(*self.water.last().unwrap());
        (goo_law::real::exp(self.air.v_over_kt * mu), self.air.activity)
    }
    pub fn done(&self) -> bool {
        self.water.len() >= DRYING_STEPS
    }
}

/// A paste on a panel of tiles: `NL` liquids and `NP` populations of particles in `P` planes, stepped on the pool.
pub struct Tiled<const P: usize, const NL: usize, const NP: usize> {
    panel: Panel<P>,
    law: Given<NL, NP, Energy<NL, NP>, Rest<NL>, Exchange<NP>>,
    pool: Pool,
    energy: f64,
    started_with: (f64, [f64; P]),
    pub side: usize,
    pub time: f64,
    pub steps: usize,
    pub shortened: usize,
    /// ns for a cell and a step, over the last tick.
    pub pace: f64,
    /// Steps taken in the last tick.
    pub at_once: usize,
}

type Energy<const NL: usize, const NP: usize> = Box<dyn Fn(&[f64; NL], &[f64; NP]) -> f64 + Sync>;
type Rest<const NL: usize> = Box<dyn Fn(&[f64; NL]) -> [f64; NL] + Sync>;
type Exchange<const NP: usize> = Box<dyn Fn(&[f64; NP], f64) -> [f64; NP] + Sync>;

/// The share of a in a drop, and of pigment where there is pigment.
pub const DROP: f64 = 0.3;
pub const PIGMENT: f64 = 0.1;
/// kT times the number density of 0.3 um spheres (J/m^3), and their mobility d^2 / 18 eta in water.
const KT_CP: f64 = 0.2865;
const MOBILITY_P: f64 = 5e-12;
/// The unequal liquids of scene 3.
const KT_C: [f64; 2] = [4.2e7, 1.35e8];
const MOBILITY: [f64; 2] = [5e-18, 1e-17];
const B: [[f64; 2]; 2] = [[0.0, 1.46e8], [1.46e8, 0.0]];

/// Whether a cell lies in one of the drops or the ring, whose middles and radii are given for a panel 192 cells wide.
fn in_drops(x: usize, y: usize) -> bool {
    let discs = [
        (52.0, 58.0, 24.0),
        (124.0, 40.0, 11.0),
        (156.0, 84.0, 6.0),
        (130.0, 112.0, 3.5),
        (100.0, 98.0, 2.0),
        (168.0, 150.0, 8.0),
        (64.0, 128.0, 4.0),
    ];
    let (x, y) = (x as f64 + 0.5, y as f64 + 0.5);
    let from = |cx: f64, cy: f64| ((x - cx).powi(2) + (y - cy).powi(2)).sqrt();
    (from(100.0, 150.0) - 26.0).abs() < 2.0 || discs.iter().any(|(cx, cy, r)| from(*cx, *cy) < *r)
}

/// Whether a cell lies in the ring alone.
fn in_ring(x: usize, y: usize) -> bool {
    let (x, y) = (x as f64 + 0.5 - 100.0, y as f64 + 0.5 - 150.0);
    ((x * x + y * y).sqrt() - 26.0).abs() < 2.0
}

fn particles(qp: &[f64; 1], liquid: f64) -> (f64, [f64; 1]) {
    k::particles_1(qp, liquid, 1.0, &[KT_CP], &[0.64], &[0.6], &[0.0], &[0.0])
}

impl Tiled<2, 2, 0> {
    /// Scene 4: drops of several sizes, some across the tiles' edges (at 64 and 128), and a ring, of liquid a in b.
    pub fn drops() -> Self {
        let law = Given {
            kt_c: KT_C,
            mobility: MOBILITY,
            kt_cp: [],
            mobility_p: [],
            energy: Box::new(|l: &[f64; 2], _: &[f64; 0]| k::mixing_2(l, 1.0, &KT_C, &B).0) as Energy<2, 0>,
            rest: Box::new(|l: &[f64; 2]| k::mixing_rest_2(l, 1.0, &KT_C, &B)) as Rest<2>,
            exchange: Box::new(|_: &[f64; 0], _: f64| []) as Exchange<0>,
        };
        let panel = Panel::from_fn(192, 192, LENGTH / CELLS as f64, |x, y| {
            let a = if in_drops(x, y) { DROP } else { 0.0 };
            [a * FILM, (1.0 - a) * FILM]
        });
        Tiled::new(panel, law)
    }
}

impl Tiled<3, 2, 1> {
    /// Scene 5: the same drops of liquid a, in a film that also carries pigment in three bars across them.
    pub fn wash() -> Self {
        let law = Given {
            kt_c: KT_C,
            mobility: MOBILITY,
            kt_cp: [KT_CP],
            mobility_p: [MOBILITY_P],
            energy: Box::new(|l: &[f64; 2], p: &[f64; 1]| {
                k::mixing_2(l, 1.0, &KT_C, &B).0 + particles(p, l[0] + l[1]).0
            }) as Energy<2, 1>,
            rest: Box::new(|l: &[f64; 2]| k::mixing_rest_2(l, 1.0, &KT_C, &B)) as Rest<2>,
            exchange: Box::new(|p: &[f64; 1], liquid: f64| particles(p, liquid).1) as Exchange<1>,
        };
        let panel = Panel::from_fn(192, 192, LENGTH / CELLS as f64, |x, y| {
            let pigment = if (24..168).contains(&x)
                && [(40, 56), (92, 104), (140, 160)]
                    .iter()
                    .any(|(top, bottom)| (*top..*bottom).contains(&y))
            {
                PIGMENT
            } else {
                0.0
            };
            let a = if in_drops(x, y) { DROP } else { 0.0 };
            let liquid = (1.0 - pigment) * FILM;
            [a * liquid, (1.0 - a) * liquid, pigment * FILM]
        });
        Tiled::new(panel, law)
    }
    /// How many cells a particle has spread by its own diffusion (Stokes-Einstein).
    pub fn pigment_reach(&self) -> f64 {
        (MOBILITY_P * KT_CP * self.time).sqrt() / self.panel.dx()
    }
}

impl<const P: usize, const NL: usize, const NP: usize> Tiled<P, NL, NP> {
    fn new(panel: Panel<P>, law: Given<NL, NP, Energy<NL, NP>, Rest<NL>, Exchange<NP>>) -> Self {
        let pool = Pool::from_env();
        let (energy, _) = diffuse::stored(&panel, &law, pool);
        let started_with = (energy, std::array::from_fn(|i| panel.total(i)));
        Tiled {
            side: panel.width(),
            panel,
            law,
            pool,
            energy,
            started_with,
            time: 0.0,
            steps: 0,
            shortened: 0,
            pace: 0.0,
            at_once: 0,
        }
    }
    fn step(&mut self) {
        let (d, after) = diffuse::step_panel(&mut self.panel, self.energy, DT, &self.law, self.pool);
        self.energy = after;
        self.shortened += (d.taken < 1.0) as usize;
        self.time += DT * d.taken;
        self.steps += 1;
    }
    /// As many steps as fit in `budget`, and at least one.
    pub fn tick(&mut self, budget: std::time::Duration, most: usize) {
        let t = std::time::Instant::now();
        let mut n = 0;
        while n == 0 || (n < most && t.elapsed() < budget) {
            self.step();
            n += 1;
        }
        self.pace = t.elapsed().as_secs_f64() * 1e9 / (n * self.panel.width() * self.panel.height()) as f64;
        self.at_once = n;
    }
    pub fn threads(&self) -> usize {
        self.pool.threads()
    }
    /// Liquid `i`'s share of the liquids in each cell, in rows.
    pub fn of_the_liquids(&self, i: usize) -> Vec<f64> {
        let mut sum = vec![0.0; self.panel.width() * self.panel.height()];
        for l in 0..NL {
            sum.iter_mut().zip(self.panel.plane(l)).for_each(|(s, q)| *s += q);
        }
        self.panel.plane(i).iter().zip(&sum).map(|(q, s)| q / s).collect()
    }
    /// Plane `i`'s share of everything in each cell, in rows.
    pub fn of_everything(&self, i: usize) -> Vec<f64> {
        let mut sum = vec![0.0; self.panel.width() * self.panel.height()];
        for l in 0..P {
            sum.iter_mut().zip(self.panel.plane(l)).for_each(|(s, q)| *s += q);
        }
        self.panel.plane(i).iter().zip(&sum).map(|(q, s)| q / s).collect()
    }
    /// The largest change in the total of any substance, over its total at the start.
    pub fn drift(&self) -> f64 {
        (0..P)
            .map(|i| (self.panel.total(i) / self.started_with.1[i] - 1.0).abs())
            .fold(0.0, f64::max)
    }
    /// The least amount of anything in any cell (m): a check, for a run without a window.
    pub fn least(&self) -> f64 {
        (0..P).flat_map(|i| self.panel.plane(i)).fold(f64::INFINITY, f64::min)
    }
    /// J: what the stored energy has fallen by.
    pub fn released(&self) -> f64 {
        self.started_with.0 - self.energy
    }
}

/// Scene 6: the paste of scene 1 on a panel, a thin wash with thick strokes on it, drying under the same air.
/// Each cell exchanges water with the air; then the liquids and the pigment diffuse, with the mobilities the
/// library gives each cell: they fall as the paste thickens, and are nothing once the liquid is a glass or the
/// pigment is packed.
pub struct Dries {
    panel: Panel<3>,
    paste: Paste<2, 1>,
    air: exchange::Air,
    pool: Pool,
    pub side: usize,
    pub started_with: f64,
    pub time: f64,
    pub left: f64,
    pub dissipated: f64,
    pub evaluations: f64,
    pub pace: f64,
    pub shortened: usize,
}

/// The thickness of a stroke (m).
pub const STROKE: f64 = 30e-6;

impl Dries {
    pub fn new() -> Dries {
        let (paste, air) = bench_paste();
        // the paste's shares as laid, in a wash a third as thick as the strokes
        let panel = Panel::from_fn(192, 192, LENGTH / CELLS as f64, |x, y| {
            let h = if in_drops(x, y) { STROKE } else { STROKE / 3.0 };
            LAID.map(|q| q / STROKE * h)
        });
        let started_with = panel.total(0);
        Dries {
            side: 192,
            panel,
            paste,
            air,
            pool: Pool::from_env(),
            started_with,
            time: 0.0,
            left: 0.0,
            dissipated: 0.0,
            evaluations: 0.0,
            pace: 0.0,
            shortened: 0,
        }
    }
    pub fn step(&mut self) {
        let t = std::time::Instant::now();
        let paste = &self.paste;
        let x = exchange::step_panel(
            &mut self.panel,
            0,
            &self.air,
            DT,
            |cell: &[f64; 3], water| paste.potential(0, &[water, cell[1]], &[cell[2]]),
            self.pool,
        );
        let (energy, _) = diffuse::stored(&self.panel, paste, self.pool);
        let (d, _) = diffuse::step_panel(&mut self.panel, energy, DT, paste, self.pool);
        self.pace = t.elapsed().as_secs_f64() * 1e9 / (self.side * self.side) as f64;
        self.left += x.left;
        self.dissipated += x.dissipated + d.dissipated;
        self.shortened += (d.taken < 1.0) as usize;
        self.evaluations = x.evaluations as f64 / (self.side * self.side) as f64;
        self.time += DT;
    }
    pub fn done(&self) -> bool {
        self.time >= 900.0
    }
    pub fn threads(&self) -> usize {
        self.pool.threads()
    }
    /// The water's share of everything, and the thickness (m), in each cell, in rows.
    pub fn water_and_thickness(&self) -> (Vec<f64>, Vec<f64>) {
        let (w, g, r) = (self.panel.plane(0), self.panel.plane(1), self.panel.plane(2));
        let h: Vec<f64> = (0..w.len()).map(|i| w[i] + g[i] + r[i]).collect();
        (w.iter().zip(&h).map(|(w, h)| w / h).collect(), h)
    }
    /// Checks, for a run without a window: the least amount of anything in any cell (m); and how far the gum
    /// arabic and the pigment have moved: the greatest change of either in a cell, over what the cell was laid with.
    pub fn checks(&self) -> (f64, f64, f64) {
        let least = (0..3).flat_map(|i| self.panel.plane(i)).fold(f64::INFINITY, f64::min);
        let moved = |i: usize| {
            let plane = self.panel.plane(i);
            (0..plane.len())
                .map(|at| {
                    let h = if in_drops(at % self.side, at / self.side) {
                        STROKE
                    } else {
                        STROKE / 3.0
                    };
                    (plane[at] / (LAID[i] / STROKE * h) - 1.0).abs()
                })
                .fold(0.0, f64::max)
        };
        (least, moved(1), moved(2))
    }
    /// The water still on the panel, over the water it started with.
    pub fn water_left(&self) -> f64 {
        self.panel.total(0) / self.started_with
    }
}

/// Scene 7: paint, seen. A red earth wash on paper with thicker strokes of the same and a ring of white, drying
/// under the air of scene 1, and looked at by a camera in front under an overcast sky: the colour of each cell is
/// worked from what it holds (goo-substance's `look`), through four diffuse directions of light or one.
pub struct Painted {
    panel: Panel<4>,
    paste: Paste<2, 2>,
    air: exchange::Air,
    pool: Pool,
    four: Look<2, 2, 5, 8>,
    one: Look<2, 2, 2, 2>,
    pub side: usize,
    pub time: f64,
    pub started_with: f64,
    pub shortened: usize,
    /// ms the last picture took, and how many cells of it had to be worked (the rest held what a cell already
    /// worked holds).
    pub looked: (f64, usize),
    /// Whether light is followed in four diffuse directions (else one).
    pub directions_four: bool,
    /// Scene 8: a lamp and a camera placed, in degrees: each one's angle from straight above and its compass
    /// bearing (0 to the right of the picture, 90 toward its bottom). None: an overcast sky and a camera in front.
    pub placed: Option<Placed>,
}

/// Where the lamp and the camera of scene 8 stand, in degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placed {
    pub lamp: (f64, f64),
    pub camera: (f64, f64),
}

/// The lamp's radius as an angle (radians): a window, about six degrees. And the sky's share of the light.
pub const LAMP_RADIUS: f64 = 0.105;
pub const SKY: f64 = 0.25;

/// The share of light the paper sends back, in every band.
pub const PAPER: f64 = 0.9;

impl Painted {
    /// Scene 8: the same painting under a lamp from the left and a camera a little to the right.
    pub fn under_a_lamp() -> Painted {
        Painted {
            placed: Some(Placed {
                lamp: (30.0, 180.0),
                camera: (20.0, 0.0),
            }),
            ..Painted::new()
        }
    }
    pub fn new() -> Painted {
        let paste = Paste::of(
            [library::water(), library::gum_arabic()],
            [library::rutile(), library::hematite()],
        );
        let air = paste.air(0, 0.5, 5e-3).expect("water evaporates");
        let pool = Pool::from_env();
        // as laid, by volume: a thin wash of red earth (hematite is strong: 0.4 % in 8 um is a salmon; 3 % is already
        // nearly opaque); thick strokes of it at 3 %; a ring of white at 20 %
        let panel = Panel::from_fn(192, 192, LENGTH / CELLS as f64, |x, y| {
            let (h, gum, white, red) = if in_ring(x, y) {
                (30e-6, 0.06, 0.20, 0.0)
            } else if in_drops(x, y) {
                (30e-6, 0.06, 0.0, 0.03)
            } else {
                (8e-6, 0.06, 0.0, 0.004)
            };
            [(1.0 - gum - white - red) * h, gum * h, white * h, red * h]
        });
        let (four, one) = (Look::new(&paste, PAPER, pool), Look::new(&paste, PAPER, pool));
        Painted {
            side: 192,
            started_with: panel.total(0),
            panel,
            paste,
            air,
            pool,
            four,
            one,
            time: 0.0,
            shortened: 0,
            looked: (0.0, 0),
            directions_four: true,
            placed: None,
        }
    }
    pub fn step(&mut self) {
        let paste = &self.paste;
        exchange::step_panel(
            &mut self.panel,
            0,
            &self.air,
            DT,
            |cell: &[f64; 4], water| paste.potential(0, &[water, cell[1]], &[cell[2], cell[3]]),
            self.pool,
        );
        let (energy, _) = diffuse::stored(&self.panel, paste, self.pool);
        let (d, _) = diffuse::step_panel(&mut self.panel, energy, DT, paste, self.pool);
        self.shortened += (d.taken < 1.0) as usize;
        self.time += DT;
    }
    pub fn done(&self) -> bool {
        self.time >= 900.0
    }
    /// The picture: each cell's colour as a display takes it, in rows. Rows are worked on the pool; within a row
    /// a cell that holds what an earlier one holds, to one part in sixteen million, takes its colour.
    pub fn picture(&mut self) -> Vec<[u8; 3]> {
        let t = std::time::Instant::now();
        let planes: [Vec<f64>; 4] = std::array::from_fn(|i| self.panel.plane(i));
        let (side, paste, four, one, use_four) = (self.side, &self.paste, &self.four, &self.one, self.directions_four);
        // under a lamp the surface's tilt matters: the film's own thickness, cell to cell, gives it
        let lighting = self.placed.map(|p| {
            Lighting::at(
                (p.lamp.0.to_radians(), p.lamp.1.to_radians()),
                LAMP_RADIUS,
                SKY,
                (p.camera.0.to_radians(), p.camera.1.to_radians()),
            )
        });
        let height: Vec<f64> = if lighting.is_some() {
            self.pool
                .map(side, |y| {
                    (0..side)
                        .map(|x| {
                            four.optics.thickness(
                                paste,
                                &[planes[0][y * side + x], planes[1][y * side + x]],
                                &[planes[2][y * side + x], planes[3][y * side + x]],
                            )
                        })
                        .collect::<Vec<f64>>()
                })
                .concat()
        } else {
            Vec::new()
        };
        let dx = self.panel.dx();
        let rows = self.pool.map(side, |y| {
            let mut seen: std::collections::HashMap<[u64; 6], [u8; 3]> = std::collections::HashMap::new();
            let row: Vec<[u8; 3]> = (0..side)
                .map(|x| {
                    let q: [f64; 4] = std::array::from_fn(|i| planes[i][y * side + x]);
                    // the surface's slope each way, from the cells either side (one side only at the panel's edge)
                    let slope = |at: usize, step: usize, coordinate: usize| -> f64 {
                        let (lo, hi) = (
                            if coordinate > 0 { at - step } else { at },
                            if coordinate + 1 < side { at + step } else { at },
                        );
                        (height[hi] - height[lo]) / (((hi - lo) / step) as f64 * dx)
                    };
                    let slopes = if lighting.is_some() {
                        (slope(y * side + x, 1, x), slope(y * side + x, side, y))
                    } else {
                        (0.0, 0.0)
                    };
                    // amounts alike to one part in sixteen million, and slopes alike to a part in a million, make
                    // one colour of eight bits
                    let key = [
                        q[0].to_bits() >> 28,
                        q[1].to_bits() >> 28,
                        q[2].to_bits() >> 28,
                        q[3].to_bits() >> 28,
                        (slopes.0 * 1e6).round() as i64 as u64,
                        (slopes.1 * 1e6).round() as i64 as u64,
                    ];
                    *seen.entry(key).or_insert_with(|| {
                        let (l, p) = ([q[0], q[1]], [q[2], q[3]]);
                        let rgb = match &lighting {
                            Some(lighting) => {
                                let size = (slopes.0 * slopes.0 + slopes.1 * slopes.1 + 1.0).sqrt();
                                let normal = [-slopes.0 / size, -slopes.1 / size, 1.0 / size];
                                if use_four {
                                    four.colour_seen(paste, &l, &p, normal, lighting)
                                } else {
                                    one.colour_seen(paste, &l, &p, normal, lighting)
                                }
                            }
                            None if use_four => four.colour(paste, &l, &p),
                            None => one.colour(paste, &l, &p),
                        };
                        rgb.map(goo_light::camera::display)
                    })
                })
                .collect();
            (row, seen.len())
        });
        self.looked = (t.elapsed().as_secs_f64() * 1e3, rows.iter().map(|r| r.1).sum());
        rows.into_iter().flat_map(|r| r.0).collect()
    }
    pub fn threads(&self) -> usize {
        self.pool.threads()
    }
    pub fn water_left(&self) -> f64 {
        self.panel.total(0) / self.started_with
    }
    /// The least amount of anything in any cell (m): a check, for a run without a window.
    pub fn least(&self) -> f64 {
        (0..4).flat_map(|i| self.panel.plane(i)).fold(f64::INFINITY, f64::min)
    }
}
