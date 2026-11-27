//! Living paint's checkpoints (docs/LIVING.md): each is a program under `src/bin` that runs a piece of goo and writes
//! one sheet to `out/living/`, with goo-sheet. What the programs share is here.
//!
//! So far: the painting the window's seventh scene shows (a red earth wash on paper with thicker strokes of the
//! same and a ring of white, drying), as a thing that can be stepped and looked at without a window. It is the
//! window's scene, laid again from its numbers: view/ is a leaf with no library to take it from.
//!
//! Nothing here is living paint yet. Its laws go in the crates that own laws (goo-law, goo-world, goo-substance);
//! this crate only runs them and shows what they did.

use goo_core::Pool;
use goo_substance::look::Look;
use goo_substance::{library, Paste};
use goo_world::panel::Panel;
use goo_world::{diffuse, exchange};

/// Cells along the painting's side, and the cell's side (m): 48 mm of paper in cells of a quarter millimetre.
pub const SIDE: usize = 192;
pub const DX: f64 = 0.016 / 64.0;
/// The share of light the paper sends back, in every band.
pub const PAPER: f64 = 0.9;

/// Whether a cell lies in the ring of white.
pub fn in_ring(x: usize, y: usize) -> bool {
    let (x, y) = (x as f64 + 0.5 - 100.0, y as f64 + 0.5 - 150.0);
    ((x * x + y * y).sqrt() - 26.0).abs() < 2.0
}

/// Whether a cell lies in one of the thick strokes (discs) or the ring.
pub fn in_strokes(x: usize, y: usize) -> bool {
    let discs = [
        (52.0, 58.0, 24.0),
        (124.0, 40.0, 11.0),
        (156.0, 84.0, 6.0),
        (130.0, 112.0, 3.5),
        (100.0, 98.0, 2.0),
        (168.0, 150.0, 8.0),
        (64.0, 128.0, 4.0),
    ];
    let (fx, fy) = (x as f64 + 0.5, y as f64 + 0.5);
    in_ring(x, y)
        || discs
            .iter()
            .any(|(cx, cy, r)| ((fx - cx).powi(2) + (fy - cy).powi(2)).sqrt() < *r)
}

/// A wash drying: water and gum arabic with rutile and hematite in them, on paper, under still air.
pub struct Painting {
    pub panel: Panel<4>,
    pub paste: Paste<2, 2>,
    air: exchange::Air,
    pool: Pool,
    look: Look<2, 2, 5, 8>,
    /// The film's time (s), and how many steps of diffusion were shortened to keep the stored energy from rising.
    pub time: f64,
    pub shortened: usize,
}

/// What a painting holds of each substance (m^3), in the order of its planes: water, gum arabic, rutile, hematite.
pub const NAMES: [&str; 4] = ["water", "gum arabic", "rutile", "hematite"];

impl Painting {
    /// As laid, by volume: a thin wash of red earth (0.4 % hematite in 8 um), thick strokes of it at 3 % in 30 um,
    /// and a ring of white at 20 %; six parts in a hundred of gum arabic everywhere; the rest water. The air is at
    /// half humidity behind 5 mm of still air.
    pub fn laid(pool: Pool) -> Painting {
        let paste = Paste::of(
            [library::water(), library::gum_arabic()],
            [library::rutile(), library::hematite()],
        );
        let air = paste.air(0, 0.5, 5e-3).expect("water evaporates");
        let panel = Panel::from_fn(SIDE, SIDE, DX, |x, y| {
            let (h, gum, white, red) = if in_ring(x, y) {
                (30e-6, 0.06, 0.20, 0.0)
            } else if in_strokes(x, y) {
                (30e-6, 0.06, 0.0, 0.03)
            } else {
                (8e-6, 0.06, 0.0, 0.004)
            };
            [(1.0 - gum - white - red) * h, gum * h, white * h, red * h]
        });
        let look = Look::new(&paste, PAPER, pool);
        Painting {
            panel,
            paste,
            air,
            pool,
            look,
            time: 0.0,
            shortened: 0,
        }
    }
    /// One step of `dt` seconds: the water exchanges with the air, then everything diffuses.
    pub fn step(&mut self, dt: f64) {
        let paste = &self.paste;
        exchange::step_panel(
            &mut self.panel,
            0,
            &self.air,
            dt,
            |cell: &[f64; 4], water| paste.potential(0, &[water, cell[1]], &[cell[2], cell[3]]),
            self.pool,
        );
        let (energy, _) = diffuse::stored(&self.panel, paste, self.pool);
        let (d, _) = diffuse::step_panel(&mut self.panel, energy, dt, paste, self.pool);
        self.shortened += (d.taken < 1.0) as usize;
        self.time += dt;
    }
    /// What the panel holds of each substance (m^3).
    pub fn holds(&self) -> [f64; 4] {
        std::array::from_fn(|i| self.panel.total(i) * DX * DX)
    }
    /// The least amount of anything in any cell (m): below nothing, some step is at fault.
    pub fn least(&self) -> f64 {
        (0..4).flat_map(|i| self.panel.plane(i)).fold(f64::INFINITY, f64::min)
    }
    /// The look: each cell's colour as a display takes it, in rows, under an overcast sky with the camera in
    /// front, light followed in four diffuse directions. Also how many cells' colours had to be worked: within a
    /// row a cell that holds what an earlier one holds, to one part in sixteen million, takes its colour.
    pub fn look(&self) -> (Vec<[u8; 3]>, usize) {
        let planes: [Vec<f64>; 4] = std::array::from_fn(|i| self.panel.plane(i));
        let (paste, look) = (&self.paste, &self.look);
        let rows = self.pool.map(SIDE, |y| {
            let mut seen: std::collections::HashMap<[u64; 4], [u8; 3]> = std::collections::HashMap::new();
            let row: Vec<[u8; 3]> = (0..SIDE)
                .map(|x| {
                    let q: [f64; 4] = std::array::from_fn(|i| planes[i][y * SIDE + x]);
                    *seen.entry(q.map(|a| a.to_bits() >> 28)).or_insert_with(|| {
                        look.colour(paste, &[q[0], q[1]], &[q[2], q[3]])
                            .map(goo_light::camera::display)
                    })
                })
                .collect();
            (row, seen.len())
        });
        let worked = rows.iter().map(|r| r.1).sum();
        (rows.into_iter().flat_map(|r| r.0).collect(), worked)
    }
    /// A map of one substance's share of everything in each cell: from the sheet's ground (nothing) to full ink
    /// at `full`. A reading of amounts, not a picture of paint.
    pub fn map_of(&self, i: usize, full: f64) -> Vec<[u8; 3]> {
        let planes: [Vec<f64>; 4] = std::array::from_fn(|k| self.panel.plane(k));
        (0..SIDE * SIDE)
            .map(|at| {
                let h: f64 = planes.iter().map(|p| p[at]).sum();
                let share = if h > 0.0 {
                    (planes[i][at] / h / full).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                // from near white to ultramarine, straight between the two
                let mix = |a: u8, b: u8| (a as f64 + (b as f64 - a as f64) * share).round() as u8;
                [mix(244, 42), mix(245, 63), mix(248, 199)]
            })
            .collect()
    }
}

/// Three cells that stand for the painting's three paints: in the thin wash, in the largest stroke, in the ring.
pub const SAMPLES: [(&str, usize, usize); 3] = [("the wash", 10, 10), ("a stroke", 52, 58), ("the ring", 126, 150)];

impl Painting {
    /// The water's share of everything in the cell at (x, y).
    pub fn water_share(&self, x: usize, y: usize) -> f64 {
        let q: [f64; 4] = std::array::from_fn(|i| self.panel.plane(i)[y * SIDE + x]);
        q[0] / q.iter().sum::<f64>()
    }
}

/// A second liquid for a binder to hold, for R1's sheet: it does not evaporate, mixes with everything as an ideal
/// liquid of small molecules does, and says of glass what it is given to say. It is no substance: every number is
/// a guess made so that the glass rule has something to be read on, and no picture of paint is claimed from it.
pub fn second(glass: Option<f64>, plasticises: Option<f64>) -> goo_substance::Liquid {
    use goo_substance::{Evidence::Guessed, Source};
    goo_substance::Liquid {
        name: "second liquid",
        rho: 1100.0,
        molar_mass: 0.9,
        hydrodynamic_radius: None,
        eta: 0.05,
        glass,
        plasticises,
        volatile: None,
        surface_tension: None,
        optics: goo_substance::optics::Dielectric::Binder { n_d: 1.48 },
        sources: &[Source {
            of: "everything",
            evidence: Guessed,
            from: "a stand-in for living paint's checkpoint R1 (docs/LIVING.md): 1100 kg/m^3, 0.9 kg/mol, 0.05 Pa s, index 1.48, no pair term with anything",
        }],
    }
}
