//! Checkpoint R0 of living paint (docs/LIVING.md): the ground. What the Rust goo does today, seen, on the machine
//! this is run on: a wash drying, looked at as it is laid, while it dries and when it is dry.
//!
//!     cargo run --release -p goo-living --bin r00        # writes out/living/r00.html and the looks beside it
//!
//! Nothing here is new physics. It is the first sheet made by Rust, and what every later sheet is made with.
//! Everything the sheet says of the painting is worked from the painting: no caption is written from memory.

use goo_core::Pool;
use goo_living::{in_ring, in_strokes, Painting, DX, NAMES, SAMPLES, SIDE};
use goo_sheet::{number, png, Chart, Plate, Series, Sheet};
use std::time::Instant;

const DT: f64 = 2.0;
const END: f64 = 900.0;
const MIDWAY: f64 = 240.0;

fn said(program: &str, arguments: &[&str]) -> String {
    std::process::Command::new(program)
        .args(arguments)
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

/// The water's share in the three sample cells, as a caption says it.
fn shares(p: &Painting) -> String {
    let said: Vec<String> = SAMPLES
        .iter()
        .map(|(name, x, y)| format!("{name} {} %", number(100.0 * p.water_share(*x, *y))))
        .collect();
    format!("water is {} of each cell", said.join(", "))
}

fn main() {
    for (name, x, y) in SAMPLES {
        let ok = match name {
            "the ring" => in_ring(x, y),
            "a stroke" => in_strokes(x, y) && !in_ring(x, y),
            _ => !in_strokes(x, y),
        };
        assert!(ok, "the sample cell for {name} is not in {name}");
    }
    let pool = Pool::from_env();
    let out = std::path::Path::new("out/living");
    std::fs::create_dir_all(out).expect("out/living can be made");

    // the same twenty steps on one thread and on all of them: the same bits, or goo is not goo
    let digest_on = |pool: Pool| {
        let mut p = Painting::laid(pool);
        for _ in 0..20 {
            p.step(DT);
        }
        p.panel.digest()
    };
    let (one, all) = (digest_on(Pool::new(1)), digest_on(pool));

    let mut painting = Painting::laid(pool);
    let laid = painting.holds();
    let t = Instant::now();
    let (look_laid, worked_laid) = painting.look();
    let look_laid_ms = t.elapsed().as_secs_f64() * 1e3;
    let said_laid = shares(&painting);
    let mut water = vec![(0.0, 100.0)];
    let (mut midway, mut map_midway, mut said_midway) = (Vec::new(), Vec::new(), String::new());
    let (mut stepping, mut steps) = (0.0, 0usize);
    while painting.time < END {
        let t = Instant::now();
        painting.step(DT);
        stepping += t.elapsed().as_secs_f64();
        steps += 1;
        if steps.is_multiple_of(5) {
            water.push((painting.time, 100.0 * painting.holds()[0] / laid[0]));
        }
        if painting.time == MIDWAY {
            midway = painting.look().0;
            map_midway = painting.map_of(0, 0.94);
            said_midway = shares(&painting);
        }
    }
    let t = Instant::now();
    let (look_dry, worked_dry) = painting.look();
    let look_dry_ms = t.elapsed().as_secs_f64() * 1e3;
    let dry = painting.holds();

    for (name, cells) in [("laid", &look_laid), ("midway", &midway), ("dry", &look_dry)] {
        let (width, big) = png::enlarged(SIDE, cells, 3);
        std::fs::write(out.join(format!("r00-{name}.png")), png::encode(width, &big)).expect("a look can be written");
    }
    // what the camera read in the three sample cells, at the three times
    let read = |look: &[[u8; 3]], x: usize, y: usize| {
        let c = look[y * SIDE + x];
        format!("{} {} {}", c[0], c[1], c[2])
    };
    let readings: Vec<Vec<String>> = SAMPLES
        .iter()
        .map(|(name, x, y)| {
            vec![
                name.to_string(),
                read(&look_laid, *x, *y),
                read(&midway, *x, *y),
                read(&look_dry, *x, *y),
            ]
        })
        .collect();

    let per_step = stepping / steps as f64;
    let mut sheet = Sheet::new(
        "Living paint R0",
        &format!("goo · living paint · R0 the ground · {}", said("date", &["-u", "+%-d %B %Y"])),
        "The Rust goo dries a wash, and this page is what it wrote about it",
        "A red earth wash on paper with thicker strokes and a ring of white, drying in still air at half humidity. Every \
         look is goo's light worked from what each cell holds. Nothing here is living paint: it is what the Rust does \
         today, and the first sheet made without a line of Python.",
    );
    sheet.section("The wash, laid, drying and dry").plates(
        &[
            Plate::look(
                SIDE,
                look_laid,
                &format!("As laid: 8 um of wash at 0.4 % hematite, 30 um strokes at 3 %, a ring of rutile at 20 %; {said_laid}."),
            ),
            Plate::look(SIDE, midway, &format!("After {MIDWAY:.0} s: {said_midway}.")),
            Plate::look(SIDE, look_dry, &format!("After {END:.0} s: {}.", shares(&painting))),
            Plate::map(
                SIDE,
                map_midway,
                &format!("The water's share of each cell after {MIDWAY:.0} s, from none (pale) to 94 % (full colour)."),
            ),
        ],
        2,
    );
    sheet.text("What the camera read in one cell of each paint, as red, green and blue of 255:");
    sheet.table(
        &[
            "cell",
            "as laid",
            &format!("after {MIDWAY:.0} s"),
            &format!("after {END:.0} s"),
        ],
        &readings,
    );
    sheet.section("The water leaves; nothing else does").chart(&Chart {
        title: format!(
            "Water left on the panel falls to {} % in {END:.0} s",
            number(water.last().map_or(0.0, |p| p.1))
        ),
        x: "the film's time, s".into(),
        y: "water left, % of what was laid".into(),
        log_x: false,
        log_y: false,
        series: vec![Series {
            name: "water".into(),
            points: water,
        }],
    });
    let rows: Vec<Vec<String>> = (0..4)
        .map(|i| {
            vec![
                NAMES[i].to_string(),
                format!("{} uL", number(laid[i] * 1e9)),
                format!("{} uL", number(dry[i] * 1e9)),
                format!("{:.1e}", (dry[i] / laid[i] - 1.0).abs()),
            ]
        })
        .collect();
    sheet.table(&["substance", "laid", "at the end", "changed by, of itself"], &rows);
    let least = painting.least();
    sheet.section("What it cost here, and whether it held").facts(&[
        (
            "panel",
            format!(
                "{SIDE} x {SIDE} cells of {} mm: {} mm of paper a side",
                number(DX * 1e3),
                number(SIDE as f64 * DX * 1e3)
            ),
        ),
        (
            "steps",
            format!(
                "{steps} of {DT:.0} s; {} shortened to keep the stored energy from rising",
                painting.shortened
            ),
        ),
        (
            "a step",
            format!(
                "{} ms on {} threads: {} ns a cell",
                number(per_step * 1e3),
                pool.threads(),
                number(per_step * 1e9 / (SIDE * SIDE) as f64)
            ),
        ),
        (
            "a look",
            format!(
                "{} ms as laid ({worked_laid} cells worked), {} ms dry ({worked_dry})",
                number(look_laid_ms),
                number(look_dry_ms)
            ),
        ),
        (
            "amounts",
            if least >= 0.0 {
                "none below nothing".to_string()
            } else {
                format!("BELOW NOTHING: {least:e} m")
            },
        ),
        (
            "the same bits on 1 thread and on all",
            if one == all {
                format!("yes: {one:016x}")
            } else {
                format!("NO: {one:016x} against {all:016x}")
            },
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
            "goo {} · {} · {} threads · written by crates/goo-living/src/bin/r00.rs with goo-sheet",
            said("git", &["rev-parse", "--short", "HEAD"]),
            said("uname", &["-sm"]),
            pool.threads()
        ),
        "The painting is the window's seventh scene (view/src/scenes.rs), laid again from its numbers. Timings are one run \
         on a shared machine."
            .into(),
    ]);
    std::fs::write(out.join("r00.html"), page).expect("the sheet can be written");
    println!(
        "water left {} %; others changed by at most {:.1e}; a step {} ms; bits {}; sheet out/living/r00.html",
        number(100.0 * dry[0] / laid[0]),
        (1..4).map(|i| (dry[i] / laid[i] - 1.0).abs()).fold(0.0, f64::max),
        number(per_step * 1e3),
        if one == all {
            "the same on 1 thread and all"
        } else {
            "DIFFER"
        }
    );
}
