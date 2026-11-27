//! Checkpoint R1 of living paint (docs/LIVING.md): glass as the mixture's.
//!
//!     cargo run --release -p goo-living --bin r01        # writes out/living/r01.html and its look beside it
//!
//! The rule is goo-substance's (`Paste::liquid_viscosity`). This program reads it three ways on a film of water,
//! gum arabic and a second liquid that is no substance (`goo_living::second`): the second liquid taken for
//! solvent, as every liquid but the binder was before R1; one that says it does not soften a glass-former; and
//! one that is a glass-former itself. Everything the sheet says is worked from the cells it describes.

use goo_core::Pool;
use goo_living::{in_strokes, second, Painting, DX, PAPER, SIDE};
use goo_sheet::{number, png, ramp, Chart, Field, Plate, Series, Sheet, MARK};
use goo_substance::look::Look;
use goo_substance::{library, Paste};
use goo_world::panel::Panel;
use goo_world::{diffuse, exchange};
use std::time::Instant;

/// What the second liquid says of glass in each reading: a short name, the same in a sentence, and its description.
const READINGS: [(&str, &str, Option<f64>, Option<f64>); 3] = [
    (
        "taken for solvent",
        "says nothing of glass and so counts as solvent, as before R1",
        None,
        None,
    ),
    (
        "does not soften",
        "says it does not soften a glass-former",
        None,
        Some(0.0),
    ),
    (
        "a glass-former",
        "is a glass-former itself, below 0.4 of solvent",
        Some(0.4),
        None,
    ),
];
/// The air: half humidity beyond 5 mm of still air, as R0's.
const HUMIDITY: f64 = 0.5;
const DT: f64 = 2.0;
/// A cell of thin wash whose right-hand neighbour is in the largest stroke, on the row through its middle.
const RIM: (usize, usize) = (27, 58);
/// R0's wash after twenty steps of 2 s, as R0's sheet printed it on this machine (commit 4899cc6).
const R0_BITS: u64 = 0xb590_2471_0c0d_5a33;

fn said(program: &str, arguments: &[&str]) -> String {
    std::process::Command::new(program)
        .args(arguments)
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

/// A map's colour for a viscosity: from 0.01 Pa s (near white) to 1e8 (full colour); a glass is the other colour.
fn colour(eta: f64) -> [u8; 3] {
    if eta.is_finite() {
        ramp((eta.log10() + 2.0) / 10.0)
    } else {
        MARK
    }
}

/// A film's liquids, of a unit thickness: water at the share `w` of them, and the second liquid at `x` of the rest.
fn film(w: f64, x: f64) -> [f64; 3] {
    [w, (1.0 - w) * (1.0 - x), (1.0 - w) * x]
}

/// The water's share at which a film with `x` of what does not evaporate the second liquid stops drying: where
/// its water's activity is the air's humidity.
fn stops(paste: &Paste<3, 0>, v_over_kt: f64, x: f64) -> f64 {
    let (mut lo, mut hi) = (1e-9, 1.0 - 1e-9);
    for _ in 0..80 {
        let m = 0.5 * (lo + hi);
        if (v_over_kt * paste.potential(0, &film(m, x), &[]).1).exp() < HUMIDITY {
            lo = m;
        } else {
            hi = m;
        }
    }
    0.5 * (lo + hi)
}

/// A viscosity as a table says it.
fn pa_s(eta: f64) -> String {
    if eta.is_finite() {
        format!("{} Pa s", number(eta))
    } else {
        "a glass".into()
    }
}

/// A wash graded in the second liquid: R0's thin wash and thick strokes of red earth, the six parts in a hundred
/// that do not evaporate going from all gum arabic at the left edge to nine tenths the second liquid at the right.
struct Graded {
    panel: Panel<4>,
    paste: Paste<3, 1>,
    air: exchange::Air,
    pool: Pool,
    shortened: usize,
}

/// The second liquid's share of what does not evaporate, as laid, in column `x`.
fn graded(x: usize) -> f64 {
    0.9 * x as f64 / (SIDE - 1) as f64
}

impl Graded {
    fn laid(glass: Option<f64>, plasticises: Option<f64>, pool: Pool) -> Graded {
        let paste = Paste::of(
            [library::water(), library::gum_arabic(), second(glass, plasticises)],
            [library::hematite()],
        );
        let air = paste.air(0, HUMIDITY, 5e-3).expect("water evaporates");
        let panel = Panel::from_fn(SIDE, SIDE, DX, |x, y| {
            let (h, red) = if in_strokes(x, y) { (30e-6, 0.03) } else { (8e-6, 0.004) };
            let f = graded(x);
            [(1.0 - 0.06 - red) * h, 0.06 * (1.0 - f) * h, 0.06 * f * h, red * h]
        });
        Graded {
            panel,
            paste,
            air,
            pool,
            shortened: 0,
        }
    }
    fn step(&mut self, dt: f64) {
        let paste = &self.paste;
        exchange::step_panel(
            &mut self.panel,
            0,
            &self.air,
            dt,
            |cell: &[f64; 4], water| paste.potential(0, &[water, cell[1], cell[2]], &[cell[3]]),
            self.pool,
        );
        let (energy, _) = diffuse::stored(&self.panel, paste, self.pool);
        let (d, _) = diffuse::step_panel(&mut self.panel, energy, dt, paste, self.pool);
        self.shortened += (d.taken < 1.0) as usize;
    }
    fn holds(&self) -> [f64; 4] {
        std::array::from_fn(|i| self.panel.total(i) * DX * DX)
    }
    fn cells(&self) -> Vec<[f64; 4]> {
        let planes: [Vec<f64>; 4] = std::array::from_fn(|i| self.panel.plane(i));
        (0..SIDE * SIDE)
            .map(|at| std::array::from_fn(|i| planes[i][at]))
            .collect()
    }
    /// Each cell's liquids' viscosity (Pa s; infinite for a glass).
    fn viscosities(&self) -> Vec<f64> {
        self.cells()
            .iter()
            .map(|q| self.paste.liquid_viscosity(&[q[0], q[1], q[2]]))
            .collect()
    }
    fn look(&self, look: &Look<3, 1, 5, 8>) -> Vec<[u8; 3]> {
        let cells = self.cells();
        let paste = &self.paste;
        self.pool
            .map(SIDE, |y| {
                (0..SIDE)
                    .map(|x| {
                        let q = cells[y * SIDE + x];
                        look.colour(paste, &[q[0], q[1], q[2]], &[q[3]])
                            .map(goo_light::camera::display)
                    })
                    .collect::<Vec<[u8; 3]>>()
            })
            .into_iter()
            .flatten()
            .collect()
    }
}

fn main() {
    let pool = Pool::from_env();
    let out = std::path::Path::new("out/living");
    std::fs::create_dir_all(out).expect("out/living can be made");
    let gum_glass = library::gum_arabic().glass.expect("gum arabic is a glass-former");

    // R0's wash, which holds only water and gum arabic: the same bits as before the rule changed, or it is not the
    // same rule for them; and what a step of it costs now
    let mut wash = Painting::laid(pool);
    for _ in 0..20 {
        wash.step(DT);
    }
    let r0_bits = wash.panel.digest();
    // then to 900 s, as R0 timed it
    let t = Instant::now();
    for _ in 0..430 {
        wash.step(DT);
    }
    let r0_step = t.elapsed().as_secs_f64() / 430.0;

    let pastes: Vec<Paste<3, 0>> = READINGS
        .iter()
        .map(|r| Paste::of([library::water(), library::gum_arabic(), second(r.2, r.3)], []))
        .collect();
    let v_over_kt = pastes[0].air(0, HUMIDITY, 5e-3).expect("water evaporates").v_over_kt;

    // 1. the whole of composition: where a film flows, where it is a glass, and where drying leaves it
    const N: usize = 140;
    const TOP: f64 = 0.5;
    let line: Vec<(f64, f64)> = (0..=100)
        .map(|n| {
            let x = n as f64 / 100.0;
            (x, stops(&pastes[0], v_over_kt, x))
        })
        .collect();
    for p in &pastes[1..] {
        // glass is no part of how liquids mix: the three readings dry to the same film
        assert_eq!(stops(p, v_over_kt, 0.5), line[50].1);
    }
    let mut fields = Vec::new();
    let mut dried_glass = Vec::new();
    for (r, paste) in READINGS.iter().zip(&pastes) {
        let cells: Vec<[u8; 3]> = (0..N * N)
            .map(|at| {
                let (x, w) = (
                    (at % N) as f64 / (N - 1) as f64,
                    TOP * (1.0 - (at / N) as f64 / (N - 1) as f64),
                );
                colour(paste.liquid_viscosity(&film(w, x)))
            })
            .collect();
        // for which shares of the second liquid the film is a glass where drying leaves it
        let glass: Vec<bool> = (0..=1000)
            .map(|n| {
                let x = n as f64 / 1000.0;
                paste
                    .liquid_viscosity(&film(stops(paste, v_over_kt, x), x))
                    .is_infinite()
            })
            .collect();
        let count = glass.iter().filter(|g| **g).count();
        let first = glass.iter().position(|g| !*g);
        let dried = match (count, first) {
            (1001, _) => "a glass whatever its share of the second liquid".to_string(),
            (0, _) => "never a glass".to_string(),
            (c, Some(f)) if c == f => format!(
                "a glass only where the second liquid is under {} of what does not evaporate",
                number(f as f64 / 1000.0)
            ),
            _ => format!("a glass at {count} of 1001 shares of the second liquid, not all on one side"),
        };
        fields.push(Field {
            caption: format!("The second liquid {}. Dried in this air the film is {dried}.", r.1),
            x: "second liquid, share of what does not evaporate".into(),
            y: "water, share of the liquids".into(),
            across: (0.0, 1.0),
            up: (0.0, TOP),
            width: N,
            cells,
            lines: vec![Series {
                name: "where the film stops drying in air at half humidity".into(),
                points: line.clone(),
            }],
        });
        dried_glass.push(dried);
    }
    // the same, as numbers: the film as drying leaves it
    let shares = [0.0, 0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0];
    let dried_rows: Vec<Vec<String>> = shares
        .iter()
        .map(|x| {
            let w = stops(&pastes[0], v_over_kt, *x);
            let mut row = vec![number(*x), number(w)];
            row.extend(pastes.iter().map(|p| pa_s(p.liquid_viscosity(&film(w, *x)))));
            row
        })
        .collect();
    // and with no water at all
    let bone_rows: Vec<Vec<String>> = [0.1, 0.19, 0.25, 0.5, 0.94]
        .iter()
        .map(|f| {
            let mut row = vec![number(*f)];
            row.extend(pastes.iter().map(|p| pa_s(p.liquid_viscosity(&[0.0, 1.0 - f, *f]))));
            row
        })
        .collect();

    // 2. one cell drying: 30 um, six parts in a hundred each of gum arabic and the second liquid, and beside it a
    // film with twelve of gum arabic alone
    let end = 1500.0;
    let air = pastes[0].air(0, HUMIDITY, 5e-3).expect("water evaporates");
    let h = 30e-6;
    let mut drying = Vec::new();
    let cell = |name: &str, paste: &Paste<3, 0>, gum: f64, other: f64| {
        let mut water = (1.0 - gum - other) * h;
        let (mut points, mut glass_at) = (Vec::new(), None);
        let mut t = 0.0;
        while t < end {
            let x = exchange::step(water, &air, DT, |q| paste.potential(0, &[q, gum * h, other * h], &[]));
            water -= x.left;
            t += DT;
            let eta = paste.liquid_viscosity(&[water, gum * h, other * h]);
            if eta.is_infinite() && glass_at.is_none() {
                glass_at = Some(t);
            }
            if eta <= 1e9 && glass_at.is_none() {
                points.push((t, eta));
            }
        }
        let share = water / (water + (gum + other) * h);
        let eta = paste.liquid_viscosity(&[water, gum * h, other * h]);
        (name.to_string(), points, glass_at, share, eta)
    };
    for (r, paste) in READINGS.iter().zip(&pastes) {
        drying.push(cell(&format!("second liquid {}", r.0), paste, 0.06, 0.06));
    }
    drying.push(cell("gum arabic alone", &pastes[0], 0.12, 0.0));
    let drying_rows: Vec<Vec<String>> = drying
        .iter()
        .map(|(name, _, glass_at, share, eta)| {
            vec![
                name.clone(),
                glass_at.map_or("never".to_string(), |t| format!("{t:.0} s")),
                number(*share),
                pa_s(*eta),
            ]
        })
        .collect();
    let never = drying
        .iter()
        .filter(|d| d.2.is_none())
        .map(|d| format!("{} ({})", d.0, pa_s(d.4)))
        .collect::<Vec<_>>();
    let chart_title = if never.is_empty() {
        format!("Every film is a glass within {end:.0} s")
    } else {
        format!("Still flowing after {end:.0} s: {}", never.join("; "))
    };

    // 3. a wash graded in the second liquid, dried, under each reading
    let dry_at = 900.0;
    let look = Look::<3, 1, 5, 8>::new(
        &Paste::of(
            [library::water(), library::gum_arabic(), second(None, None)],
            [library::hematite()],
        ),
        PAPER,
        pool,
    );
    let mut plates = Vec::new();
    let mut looks = Vec::new();
    let mut panel_rows = Vec::new();
    let (mut stepping, mut steps) = (0.0, 0usize);
    let mut conserved = Vec::new();
    let mut kept_beside_rim = Vec::new();
    for r in READINGS {
        let mut wash = Graded::laid(r.2, r.3, pool);
        let laid = wash.holds();
        let mut t = 0.0;
        while t < dry_at {
            let clock = Instant::now();
            wash.step(DT);
            stepping += clock.elapsed().as_secs_f64();
            steps += 1;
            t += DT;
        }
        let eta = wash.viscosities();
        let glass = eta.iter().filter(|e| e.is_infinite()).count();
        // along the thin wash's top row: the columns that are a glass, as shares of the second liquid as laid
        let row: Vec<bool> = (0..SIDE).map(|x| eta[2 * SIDE + x].is_infinite()).collect();
        let edge = row.iter().position(|g| !*g);
        let along = match (row.iter().filter(|g| **g).count(), edge) {
            (c, None) if c == SIDE => "a glass from edge to edge".to_string(),
            (0, _) => "nowhere a glass".to_string(),
            (c, Some(e)) if c == e => format!(
                "a glass up to {} of the second liquid (column {e} of {SIDE})",
                number(graded(e))
            ),
            _ => "a glass in more than one stretch".to_string(),
        };
        plates.push(Plate::map(
            SIDE,
            eta.iter().map(|e| colour(*e)).collect(),
            &format!(
                "The liquids' viscosity in each cell after {dry_at:.0} s, the second liquid {}: {} % of the cells are a glass; the thin wash is {along}.",
                r.0,
                number(100.0 * glass as f64 / eta.len() as f64)
            ),
        ));
        let held = wash.holds();
        // the cell of thin wash beside the largest stroke's rim, on the row through the stroke's middle: what it
        // has left of the second liquid it was laid with. The rest went into the stroke, which stayed wet longer
        let (rim_x, rim_y) = RIM;
        assert!(!in_strokes(rim_x, rim_y) && in_strokes(rim_x + 1, rim_y));
        let kept = wash.cells()[rim_y * SIDE + rim_x][2] / (0.06 * graded(rim_x) * 8e-6);
        panel_rows.push(vec![
            format!("second liquid {}", r.0),
            format!("{} %", number(100.0 * glass as f64 / eta.len() as f64)),
            along,
            format!("{} %", number(100.0 * kept)),
            format!("{} %", number(100.0 * held[0] / laid[0])),
            format!("{}", wash.shortened),
        ]);
        conserved.push((1..4).map(|i| (held[i] / laid[i] - 1.0).abs()).fold(0.0, f64::max));
        kept_beside_rim.push(100.0 * kept);
        looks.push(wash.look(&look));
    }
    // the readings look the same, or they do not: the greatest difference of any cell's reading from the first's
    let apart = |a: &[[u8; 3]], b: &[[u8; 3]]| {
        a.iter()
            .zip(b)
            .flat_map(|(p, q)| (0..3).map(move |c| (p[c] as i32 - q[c] as i32).abs()))
            .max()
            .unwrap_or(0)
    };
    let (apart_1, apart_2) = (apart(&looks[0], &looks[1]), apart(&looks[0], &looks[2]));
    let (width, big) = png::enlarged(SIDE, &looks[1], 3);
    std::fs::write(out.join("r01-dry.png"), png::encode(width, &big)).expect("a look can be written");
    plates.insert(
        0,
        Plate::look(
            SIDE,
            looks[1].clone(),
            &format!(
                "The graded wash after {dry_at:.0} s, the second liquid one that does not soften. Under the other two readings \
                 no cell's reading is more than {} of 255 from this one: the rule changes what can still move, and at this \
                 size nothing that moves shows.",
                apart_1.max(apart_2).max(apart(&looks[1], &looks[2]))
            ),
        ),
    );

    let per_step = stepping / steps as f64;
    let key: Vec<(String, [u8; 3])> = [-2, 0, 2, 4, 6, 8]
        .iter()
        .map(|e| {
            (
                match e {
                    -2 => "0.01 Pa s".to_string(),
                    0 => "1".to_string(),
                    2 => "100".to_string(),
                    8 => "1e8 and past it".to_string(),
                    e => format!("1e{e}"),
                },
                colour(10f64.powi(*e)),
            )
        })
        .chain(std::iter::once(("a glass".to_string(), MARK)))
        .collect();
    let key: Vec<(&str, [u8; 3])> = key.iter().map(|(n, c)| (n.as_str(), *c)).collect();

    let mut sheet = Sheet::new(
        "Living paint R1",
        &format!("goo · living paint · R1 glass · {}", said("date", &["-u", "+%-d %B %Y"])),
        "A film is a glass by what all its liquids are, not by which of them is the binder",
        &format!(
            "Before this checkpoint a binder's solvent was every other liquid in the cell, so gum arabic holding a quarter \
             of anything that is not gum arabic never set. Now each liquid says how it softens a glass-former, or that it is \
             one, and the mixture is a glass on one side of a line straight in its shares. Gum arabic in water alone is \
             worked exactly as it was, at its glass composition of {}: R0's wash steps to the same bits.",
            number(gum_glass)
        ),
    );
    sheet
        .section("Where a film of water, gum arabic and a second liquid flows")
        .text(
            "Each map is every film of the three: the second liquid's share of what does not evaporate across, the water's \
             share of the liquids up. A film dries straight down its column and stops at the dark line, where its water is \
             at the air's humidity. It has set if the line there runs through glass. A glass here is where the rule's \
             viscosity is without bound; the band of full colour beside it is past 1e8 Pa s, and nothing moves there in a \
             painting's time either.",
        )
        .fields(&fields, &key)
        .text(&format!(
            "The line is the same in all three: glass is no part of how liquids mix. It rises to the right because the \
             second liquid here holds water as any liquid of small molecules with no pair term does ({} of water at half \
             humidity on its own, against gum arabic's {}), and that water softens the film whatever the second liquid says. \
             What a dry film holds is the mixing law's to say, and living paint's body will have to keep water out to set: \
             that is gate Q3's question, at R4.",
            number(line[100].1),
            number(line[0].1)
        ))
        .text("The film as drying leaves it in air at half humidity, by the second liquid's share of what does not evaporate:")
        .table(
            &[
                "second liquid",
                "water held",
                &format!("second liquid {}", READINGS[0].0),
                READINGS[1].0,
                READINGS[2].0,
            ],
            &dried_rows,
        )
        .text("And with no water in it at all (the dry film of docs/NEGATIVE.md 1), by the second liquid's share of the liquids:")
        .table(
            &[
                "second liquid",
                &format!("second liquid {}", READINGS[0].0),
                READINGS[1].0,
                READINGS[2].0,
            ],
            &bone_rows,
        );
    sheet
        .section("One cell drying")
        .text(
            "30 um of film in R0's air: six parts in a hundred of gum arabic and six of the second liquid, read three ways, \
             and a film with twelve of gum arabic alone. A line stops where it passes 1e9 Pa s on the way to a glass.",
        )
        .chart(&Chart {
            title: chart_title,
            x: "the film's time, s".into(),
            y: "the liquids' viscosity, Pa s".into(),
            log_x: false,
            log_y: true,
            series: drying
                .iter()
                .map(|d| Series {
                    name: d.0.replace("second liquid ", ""),
                    points: d.1.clone(),
                })
                .collect(),
        })
        .table(
            &["film", "a glass after", "water held at the end, share of the liquids", "at the end"],
            &drying_rows,
        );
    sheet
        .section("A wash graded in the second liquid, dried")
        .text(&format!(
            "R0's thin wash and thick strokes of red earth on {SIDE} x {SIDE} cells of {} mm. Of the six parts in a hundred \
             that do not evaporate, the second liquid is none at the left edge and nine tenths at the right. The same \
             painting was dried three times, once under each reading.",
            number(DX * 1e3)
        ))
        .plates(&plates, 2)
        .key(&key)
        .table(
            &[
                "reading",
                "cells a glass",
                "the thin wash",
                "second liquid kept beside a rim",
                "water left",
                "steps shortened",
            ],
            &panel_rows,
        )
        .text(&format!(
            "The rings in the maps are the strokes' rims. A thin wash dries before the thick stroke beside it, and while the \
             stroke is still wet what the wash holds diffuses into it. The fourth column is how much of the second liquid it \
             was laid with is left in one cell of thin wash beside the largest stroke (column {}, row {}). The three readings \
             are within {} of a point of one another: the wash gives it up while it is still wet, before any reading calls it \
             set. On this painting the rule decides which cells are a glass and almost nothing of where matter ends up.",
            RIM.0,
            RIM.1,
            number(
                kept_beside_rim.iter().fold(0.0, |a: f64, b| a.max(*b))
                    - kept_beside_rim.iter().fold(f64::INFINITY, |a: f64, b| a.min(*b))
            )
        ));
    sheet.section("What it cost here, and whether it held").facts(&[
        (
            "R0's wash after twenty steps",
            if r0_bits == R0_BITS {
                format!("the bits it had at R0: {r0_bits:016x}")
            } else {
                format!("NOT the bits it had at R0: {r0_bits:016x} against {R0_BITS:016x}")
            },
        ),
        (
            "a step of R0's wash",
            format!(
                "{} ms on {} threads over the same 900 s; 11 ms at R0",
                number(r0_step * 1e3),
                pool.threads()
            ),
        ),
        (
            "a step of the graded wash",
            format!(
                "{} ms: {} ns a cell, three liquids and a pigment",
                number(per_step * 1e3),
                number(per_step * 1e9 / (SIDE * SIDE) as f64)
            ),
        ),
        (
            "gum arabic, the second liquid and hematite",
            format!(
                "each changed by under {:.0e} of itself in every run",
                conserved.iter().fold(0.0, |a: f64, b| a.max(*b))
            ),
        ),
        (
            "the second liquid",
            "no substance: 1100 kg/m^3, 0.9 kg/mol, 0.05 Pa s, no pair term; every number a guess".to_string(),
        ),
    ]);
    let build = std::fs::read_to_string("out/build/latest.txt").unwrap_or_default();
    if !build.is_empty() {
        let stages: Vec<&str> = build
            .lines()
            .take_while(|l| !l.trim_start().starts_with("probe"))
            .collect();
        sheet
            .section("The build service's last run on this machine")
            .verbatim(&stages.join("\n"));
    }
    let page = sheet.finish(&[
        format!(
            "goo {} · {} · {} threads · written by crates/goo-living/src/bin/r01.rs with goo-sheet",
            said("git", &["rev-parse", "--short", "HEAD"]),
            said("uname", &["-sm"]),
            pool.threads()
        ),
        "The rule is Paste::liquid_viscosity in crates/goo-substance/src/paste.rs; its tests are the module glass of that \
         crate's tests. Timings are one run on a shared machine."
            .into(),
    ]);
    std::fs::write(out.join("r01.html"), page).expect("the sheet can be written");
    println!(
        "R0's bits {}; dried at half humidity: {}; sheet out/living/r01.html",
        if r0_bits == R0_BITS { "kept" } else { "CHANGED" },
        dried_glass.join(" | ")
    );
}
