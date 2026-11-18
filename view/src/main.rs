//! goo view: a window onto goo's Rust core.
//!
//! It runs the core's own steps and draws what they do, so that what the tests assert can be watched:
//!
//! ```text
//! 1   a cell of paste dries          water, gum arabic and rutile under air at 50 % humidity
//! 2   two equal liquids meet         our step beside the law (the same step on a grid eight times finer)
//! 3   unequal liquids that repel     the hard case: our step carries too little while the front is under a cell wide
//! 4   drops on a panel of tiles      the same liquids in two dimensions, 3 x 3 tiles, stepped on every thread
//! 5   pigment in a wash              the same drops in a film that carries pigment: the liquids mix, the pigment stays
//! 6   a paste dries on a panel       scene 1's paste as a thin wash with thick strokes: every cell under the air
//! 7   paint, seen                    a red earth wash, strokes and a ring of white drying on paper, in their own colours
//!                                    (d: follow light in four diffuse directions, or in one)
//! 8   paint under a lamp             the same painting under a lamp and a little sky, from a camera to one side: the
//!                                    lamp shows in wet paint where the surface stands half way, and not in matte
//!                                    (arrows move the lamp; [ ] , . the camera)
//! space  run or pause      s  one step      r  start again      cmd-q  quit
//! ```
//!
//! The picture is only redrawn while the window is visible; the scene itself keeps stepping behind other windows.
//! `--ahead N` opens on the scene as it is after N ticks, paused. `GOO_VIEW_TRACE=1` prints every tick and key. `--time` prints how long a step of each scene takes and exits;
//! `--check` runs every scene to its end without a window and says whether its amounts stayed sound.
//! `cargo run --release` from `view/` (add `-- 1` to `-- 8` to open on a scene).
//! It is a leaf: the core does not know it exists. The scenes are small enough to step from the window's own thread
//! (scenes 4 and 5 hand their tiles to the pool and wait); a real panel will step apart and the window hold a snapshot.
mod scenes;

use gpui::{
    actions, div, img, prelude::*, px, rgb, size, App, AppContext, Bounds, Context, FocusHandle, Hsla, KeyBinding,
    KeyDownEvent, Menu, MenuItem, RenderImage, TitlebarOptions, Window, WindowBounds, WindowOptions,
};
use gpui_platform::application;
use scenes::{Dries, Drying, Meeting, Painted, Tiled, CELLS, DROP, FILM, PAPER, PIGMENT, STROKE};
use smallvec::smallvec;
use std::sync::Arc;
use std::time::Duration;

actions!(goo_view, [Quit]);

const BG: u32 = 0x131417;
const PANEL: u32 = 0x1b1d22;
const TEXT: u32 = 0xdcdee3;
const DIM: u32 = 0x9aa0aa;
const FAINT: u32 = 0x666b75;
const OURS: u32 = 0x8f9dff;
const LAW: u32 = 0x5a606c;
const AIR: u32 = 0xe39279;
const UI: &str = ".SystemUIFont";
const MONO: &str = "Menlo";
const CHART: f32 = 520.0;
/// Pixels along a cell of a picture: of scene 4's one, and of scene 5's two.
const ZOOM: usize = 3;
const ZOOM_TWO: usize = 2;

fn c(x: u32) -> Hsla {
    rgb(x).into()
}

enum Scene {
    Drying(Drying),
    Meeting(Meeting),
    Drops(Box<Tiled<2, 2, 0>>),
    Wash(Box<Tiled<3, 2, 1>>),
    Dries(Box<Dries>),
    Painted(Box<Painted>),
}

struct View {
    scene: Scene,
    which: u8,
    running: bool,
    focus: FocusHandle,
    /// The pictures of scene 4 or 5, and the scene and step they were made at.
    pictures: Vec<Arc<RenderImage>>,
    pictured: Option<(u8, usize)>,
}

impl View {
    fn new(window: &mut Window, cx: &mut Context<Self>, which: u8, ahead: Option<usize>) -> View {
        let mut v = View {
            scene: scene(which),
            which,
            running: true,
            focus: cx.focus_handle(),
            pictures: Vec::new(),
            pictured: None,
        };
        if let Some(n) = ahead {
            // open on the scene as it is after n ticks, and wait there
            (0..n).for_each(|_| v.step());
            v.running = false;
        }
        window.focus(&v.focus, cx);
        cx.spawn(async move |this, cx| loop {
            cx.background_executor().timer(Duration::from_millis(33)).await;
            if std::env::var("GOO_VIEW_TRACE").is_ok() {
                eprintln!("tick");
            }
            if this.update(cx, |v: &mut View, cx| v.tick(cx)).is_err() {
                break;
            }
        })
        .detach();
        v
    }
    fn step(&mut self) {
        match &mut self.scene {
            Scene::Drying(d) if !d.done() => d.step(),
            Scene::Meeting(m) => m.step(),
            // as many steps as fit in a third of a frame, so that the window stays quick
            Scene::Drops(d) => d.tick(Duration::from_millis(11), 16),
            Scene::Wash(d) => d.tick(Duration::from_millis(11), 16),
            Scene::Dries(d) if !d.done() => d.step(),
            Scene::Painted(d) if !d.done() => d.step(),
            _ => self.running = false,
        }
    }
    fn tick(&mut self, cx: &mut Context<Self>) {
        if self.running {
            self.step();
            cx.notify();
        }
    }
    fn on_key(&mut self, e: &KeyDownEvent, cx: &mut Context<Self>) {
        if std::env::var("GOO_VIEW_TRACE").is_ok() {
            eprintln!("key {:?}", e.keystroke.key);
        }
        match e.keystroke.key.as_str() {
            "space" => self.running = !self.running,
            "s" => {
                self.running = false;
                self.step();
            }
            "r" => {
                self.scene = scene(self.which);
                self.pictured = None;
            }
            "d" => {
                if let Scene::Painted(p) = &mut self.scene {
                    p.directions_four = !p.directions_four;
                    self.pictured = None;
                }
            }
            k @ ("left" | "right" | "up" | "down" | "[" | "]" | "," | ".") => {
                // scene 8: the lamp by the arrows, the camera by the brackets and the comma and stop
                let Scene::Painted(p) = &mut self.scene else { return };
                let Some(placed) = &mut p.placed else { return };
                let turn = |bearing: &mut f64, by: f64| *bearing = (*bearing + by).rem_euclid(360.0);
                let lean = |tilt: &mut f64, by: f64| *tilt = (*tilt + by).clamp(0.0, 80.0);
                match k {
                    "left" => turn(&mut placed.lamp.1, -10.0),
                    "right" => turn(&mut placed.lamp.1, 10.0),
                    "up" => lean(&mut placed.lamp.0, -5.0),
                    "down" => lean(&mut placed.lamp.0, 5.0),
                    "," => turn(&mut placed.camera.1, -10.0),
                    "." => turn(&mut placed.camera.1, 10.0),
                    "[" => lean(&mut placed.camera.0, -5.0),
                    _ => lean(&mut placed.camera.0, 5.0),
                }
                self.pictured = None;
            }
            k @ ("1" | "2" | "3" | "4" | "5" | "6" | "7" | "8") => {
                self.which = k.parse().unwrap();
                self.scene = scene(self.which);
                self.pictured = None;
                self.running = true;
            }
            _ => return,
        }
        cx.notify();
    }
}

fn scene(which: u8) -> Scene {
    match which {
        1 => Scene::Drying(Drying::new()),
        2 => Scene::Meeting(Meeting::ideal()),
        3 => Scene::Meeting(Meeting::unequal()),
        4 => Scene::Drops(Box::new(Tiled::drops())),
        5 => Scene::Wash(Box::new(Tiled::wash())),
        6 => Scene::Dries(Box::new(Dries::new())),
        7 => Scene::Painted(Box::new(Painted::new())),
        _ => Scene::Painted(Box::new(Painted::under_a_lamp())),
    }
}

fn fact(k: &str, v: String) -> impl IntoElement {
    div()
        .flex()
        .gap(px(8.0))
        .child(div().text_color(c(DIM)).child(k.to_string()))
        .child(div().font_family(MONO).text_color(c(TEXT)).child(v))
}

fn bar(share: f64, colour: u32) -> impl IntoElement {
    div().flex_1().h(px(CHART * share.clamp(0.0, 1.0) as f32)).bg(c(colour))
}

fn legend(colour: u32, what: &str) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .gap(px(6.0))
        .child(div().w(px(10.0)).h(px(10.0)).bg(c(colour)))
        .child(div().text_color(c(DIM)).child(what.to_string()))
}

/// A picture of cells' own colours, each cell `k` pixels square.
fn picture_of(colours: &[[u8; 3]], side: usize, k: usize) -> Arc<RenderImage> {
    let wide = side * k;
    let mut buf = vec![0u8; wide * wide * 4];
    for (at, rgb) in colours.iter().enumerate() {
        let (x, y) = (at % side, at / side);
        for dy in 0..k {
            for dx in 0..k {
                let o = ((y * k + dy) * wide + x * k + dx) * 4;
                // GPUI's atlas wants blue first
                buf[o..o + 4].copy_from_slice(&[rgb[2], rgb[1], rgb[0], 255]);
            }
        }
    }
    let frame = image::RgbaImage::from_raw(wide as u32, wide as u32, buf).expect("buffer size");
    Arc::new(RenderImage::new(smallvec![image::Frame::new(frame)]))
}

/// A share of each cell of a square panel `side` cells wide, 0 to `full`, as a colour from the panel's ground to
/// `colour`, each cell `k` pixels square. A reading, not a picture of paint: the core has no light yet.
fn picture(shares: &[f64], side: usize, full: f64, colour: u32, k: usize) -> Arc<RenderImage> {
    let ground = [0x1b, 0x1d, 0x22];
    let to = [(colour >> 16) as u8, (colour >> 8) as u8, colour as u8];
    let wide = side * k;
    let mut buf = vec![0u8; wide * wide * 4];
    for (at, share) in shares.iter().enumerate() {
        let t = (share / full).clamp(0.0, 1.0);
        let rgb: [u8; 3] =
            std::array::from_fn(|ch| (ground[ch] as f64 + t * (to[ch] as f64 - ground[ch] as f64) + 0.5) as u8);
        let (x, y) = (at % side, at / side);
        for dy in 0..k {
            for dx in 0..k {
                let o = ((y * k + dy) * wide + x * k + dx) * 4;
                // GPUI's atlas wants blue first
                buf[o..o + 4].copy_from_slice(&[rgb[2], rgb[1], rgb[0], 255]);
            }
        }
    }
    let frame = image::RgbaImage::from_raw(wide as u32, wide as u32, buf).expect("buffer size");
    Arc::new(RenderImage::new(smallvec![image::Frame::new(frame)]))
}

/// The facts every tiled scene shows.
fn tiled_facts<const P: usize, const NL: usize, const NP: usize>(d: &Tiled<P, NL, NP>) -> Vec<gpui::AnyElement> {
    vec![
        fact("time", format!("{:.0} s", d.time)).into_any_element(),
        fact("steps", format!("{} ({} a tick)", d.steps, d.at_once)).into_any_element(),
        fact(
            "a cell and a step",
            format!("{:.0} ns on {} threads", d.pace, d.threads()),
        )
        .into_any_element(),
        fact("any substance's total, change", format!("{:.1e}", d.drift())).into_any_element(),
        fact("energy released", format!("{:.4e} J", d.released())).into_any_element(),
        fact("steps shortened", format!("{}", d.shortened)).into_any_element(),
    ]
}

impl View {
    /// What scene 7's picture depends on: the step it is at, and how light is followed.
    fn painted_at(&self) -> usize {
        match &self.scene {
            Scene::Painted(d) => 2 * (d.time / 2.0) as usize + d.directions_four as usize,
            _ => 0,
        }
    }
}

impl Render for View {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let (pictured, painted_at) = (self.pictured, self.painted_at());
        let made = match &mut self.scene {
            Scene::Drops(d) if pictured != Some((4, d.steps)) => Some((
                vec![picture(&d.of_the_liquids(0), d.side, DROP, OURS, ZOOM)],
                (4, d.steps),
            )),
            Scene::Wash(d) if pictured != Some((5, d.steps)) => Some((
                vec![
                    picture(&d.of_the_liquids(0), d.side, DROP, OURS, ZOOM_TWO),
                    picture(&d.of_everything(2), d.side, PIGMENT, AIR, ZOOM_TWO),
                ],
                (5, d.steps),
            )),
            Scene::Painted(d) if pictured != Some((7, painted_at)) => {
                let colours = d.picture();
                Some((vec![picture_of(&colours, d.side, ZOOM)], (7, painted_at)))
            }
            Scene::Dries(d) if pictured != Some((6, (d.time / 2.0) as usize)) => {
                let (water, thickness) = d.water_and_thickness();
                Some((
                    vec![
                        picture(&water, d.side, 0.6, OURS, ZOOM_TWO),
                        picture(&thickness, d.side, STROKE, TEXT, ZOOM_TWO),
                    ],
                    (6, (d.time / 2.0) as usize),
                ))
            }
            _ => None,
        };
        if let Some((pictures, at)) = made {
            // the pictures before these leave the atlas
            for old in std::mem::replace(&mut self.pictures, pictures) {
                let _ = window.drop_image(old);
            }
            self.pictured = Some(at);
        }
        let (title, about, chart, legends, facts): (
            String,
            String,
            gpui::AnyElement,
            gpui::AnyElement,
            Vec<gpui::AnyElement>,
        ) = match &self.scene {
            Scene::Drying(d) => {
                let now = *d.water.last().unwrap();
                let (film, air) = d.activities();
                // a slot for every step the scene will take, so that the curve grows from the left
                let bars = div().flex().items_end().h(px(CHART)).gap(px(1.0)).children(
                    (0..scenes::DRYING_STEPS).map(|i| bar(d.water.get(i).map_or(0.0, |w| w / d.start), OURS)),
                );
                (
                    "a cell of paste dries".into(),
                    "water, gum arabic and rutile, 30 um, under air at 50 % humidity; each bar is the water left after one more step of 2 s".into(),
                    bars.into_any_element(),
                    div().flex().gap(px(18.0)).child(legend(OURS, "water in the film")).into_any_element(),
                    vec![
                        fact("time", format!("{:.0} s", d.time)).into_any_element(),
                        fact("water", format!("{:.4} um of {:.1}", now * 1e6, d.start * 1e6)).into_any_element(),
                        fact("activity of water, film | air", format!("{film:.6} | {air}")).into_any_element(),
                        fact("dissipated", format!("{:.4e} J/m^2", d.dissipated)).into_any_element(),
                        fact("the steps' own share", format!("{:.3e} J/m^2", d.numerical)).into_any_element(),
                    ],
                )
            }
            Scene::Meeting(m) => {
                let law = m.law();
                let top = 0.34 * FILM;
                let bars = div()
                    .flex()
                    .items_end()
                    .h(px(CHART))
                    .gap(px(2.0))
                    .children((0..CELLS).map(|i| {
                        div()
                            .flex()
                            .items_end()
                            .flex_1()
                            .h(px(CHART))
                            .child(bar(m.coarse[0][i] / top, OURS))
                            .child(bar(law[i] / top, LAW))
                    }));
                let total: f64 = m.coarse[0].iter().sum();
                (
                    m.name.into(),
                    format!("{}; a starts at share 0.3 in the left half and is absent from the right. 64 cells, steps of 2 s", m.about),
                    bars.into_any_element(),
                    div().flex().gap(px(18.0)).child(legend(OURS, "this step: a in each cell")).child(legend(LAW, "the law: the same step on a grid eight times finer")).into_any_element(),
                    vec![
                        fact("time", format!("{:.0} s", m.time)).into_any_element(),
                        fact("a has spread", format!("{:.2} cells", m.reach())).into_any_element(),
                        fact("distance from the law", format!("{:.2} % of the film", 100.0 * m.distance())).into_any_element(),
                        fact("a in the row", format!("{:.12e} m^2", total * 0.016 / CELLS as f64)).into_any_element(),
                        fact("energy released", format!("{:.4e} J/m", m.released)).into_any_element(),
                        fact("steps shortened", format!("{}", m.shortened)).into_any_element(),
                    ],
                )
            }
            Scene::Drops(d) => {
                let side = px((ZOOM * d.side) as f32);
                (
                    "drops on a panel of tiles".into(),
                    "the unequal liquids of scene 3 in two dimensions: drops and a ring of a (share 0.3) in a film of b, 192 x 192 cells in 3 x 3 tiles, steps of 2 s".into(),
                    div().flex().justify_center().child(img(self.pictures[0].clone()).w(side).h(side)).into_any_element(),
                    div().flex().gap(px(18.0)).child(legend(0x1b1d22, "no a")).child(legend(OURS, "a at share 0.3 (a reading of the amounts, not paint: no light yet)")).into_any_element(),
                    tiled_facts(d),
                )
            }
            Scene::Wash(d) => {
                let side = px((ZOOM_TWO * d.side) as f32);
                let mut facts = tiled_facts(d);
                facts.insert(
                    1,
                    fact(
                        "a pigment particle has spread",
                        format!("{:.2} cells", d.pigment_reach()),
                    )
                    .into_any_element(),
                );
                (
                    "pigment in a wash".into(),
                    "the drops of scene 4 in a film that also carries pigment (0.3 um particles at a share of 0.1, in three bars). The liquids mix among themselves; a particle moves only against the solution it is in, at its own slow rate".into(),
                    div().flex().justify_center().gap(px(24.0)).child(img(self.pictures[0].clone()).w(side).h(side)).child(img(self.pictures[1].clone()).w(side).h(side)).into_any_element(),
                    div().flex().gap(px(18.0)).child(legend(OURS, "left: liquid a's share of the liquids (0 to 0.3)")).child(legend(AIR, "right: the pigment's share of everything (0 to 0.1); readings of the amounts, not paint")).into_any_element(),
                    facts,
                )
            }
            Scene::Dries(d) => {
                let side = px((ZOOM_TWO * d.side) as f32);
                (
                    "a paste dries on a panel".into(),
                    "water, gum arabic and rutile as in scene 1: a wash 10 um thick with strokes of 30 um on it, under air at 50 % humidity. Each cell gives its water to the air by the law of scene 1; water, gum and pigment may then diffuse, each with the mobility the substance library gives it in that cell (nothing, once the liquid is a glass or the pigment packed). Nothing flows yet, so the film does not level".into(),
                    div().flex().justify_center().gap(px(24.0)).child(img(self.pictures[0].clone()).w(side).h(side)).child(img(self.pictures[1].clone()).w(side).h(side)).into_any_element(),
                    div().flex().gap(px(18.0)).child(legend(OURS, "left: water's share of the paste (0 to 0.6)")).child(legend(TEXT, "right: the film's thickness (0 to 30 um); readings of the amounts, not paint")).into_any_element(),
                    vec![
                        fact("time", format!("{:.0} s", d.time)).into_any_element(),
                        fact("water left on the panel", format!("{:.1} %", 100.0 * d.water_left())).into_any_element(),
                        fact("gone to the air", format!("{:.3e} m^3", d.left)).into_any_element(),
                        fact("dissipated", format!("{:.4e} J", d.dissipated)).into_any_element(),
                        fact("the potential worked out", format!("{:.1} times a cell", d.evaluations)).into_any_element(),
                        fact("a cell and a step", format!("{:.0} ns on {} threads", d.pace, d.threads())).into_any_element(),
                    ],
                )
            }
            Scene::Painted(d) if d.placed.is_some() => {
                let side = px((ZOOM * d.side) as f32);
                let placed = d.placed.expect("scene 8");
                (
                    "paint under a lamp".into(),
                    format!("the painting of scene 7 under a lamp six degrees across, with a quarter of the light from the sky. The surface tilts as the film's own thickness does, so the lamp shows in wet paint where the surface stands half way between lamp and camera, and hardly where pigment stands out of its binder. Light followed in {} (d)", if d.directions_four { "four diffuse directions" } else { "one diffuse direction" }),
                    div().flex().justify_center().child(img(self.pictures[0].clone()).w(side).h(side)).into_any_element(),
                    div().text_color(c(DIM)).child("arrows move the lamp, [ ] and , . the camera. Assumed: how rough an exposed pigment's surface is; no cell shades another; the stand-ins of scene 7").into_any_element(),
                    vec![
                        fact("time", format!("{:.0} s", d.time)).into_any_element(),
                        fact("lamp", format!("{:.0} from above, bearing {:.0}", placed.lamp.0, placed.lamp.1)).into_any_element(),
                        fact("camera", format!("{:.0} from above, bearing {:.0}", placed.camera.0, placed.camera.1)).into_any_element(),
                        fact("water left", format!("{:.1} %", 100.0 * d.water_left())).into_any_element(),
                        fact("the picture", format!("{:.0} ms, {} cells worked of {}", d.looked.0, d.looked.1, d.side * d.side)).into_any_element(),
                    ],
                )
            }
            Scene::Painted(d) => {
                let side = px((ZOOM * d.side) as f32);
                (
                    "paint, seen".into(),
                    format!("a thin red earth (hematite) wash on paper, thick strokes of it and a ring of white (rutile), in gum arabic and water, drying under air at 50 % humidity. Each cell's colour is worked from what it holds: a camera in front, under an overcast sky, light followed in {} (d changes it). Paper sends back {PAPER} of the light", if d.directions_four { "four diffuse directions" } else { "one diffuse direction" }),
                    div().flex().justify_center().child(img(self.pictures[0].clone()).w(side).h(side)).into_any_element(),
                    div().text_color(c(DIM)).child("the observer and the daylight are stand-ins (an analytic fit and a black body); the surface is smooth and level; crowded pigment scatters as if alone").into_any_element(),
                    vec![
                        fact("time", format!("{:.0} s", d.time)).into_any_element(),
                        fact("water left", format!("{:.1} %", 100.0 * d.water_left())).into_any_element(),
                        fact("the picture", format!("{:.0} ms on {} threads, {} cells worked of {}", d.looked.0, d.threads(), d.looked.1, d.side * d.side)).into_any_element(),
                        fact("diffusion's steps shortened", format!("{}", d.shortened)).into_any_element(),
                    ],
                )
            }
        };
        div()
            .id("view")
            .key_context("View")
            .track_focus(&self.focus)
            .size_full()
            .flex()
            .flex_col()
            .gap(px(14.0))
            .p(px(22.0))
            .bg(c(BG))
            .text_color(c(TEXT))
            .font_family(UI)
            .text_size(px(12.5))
            .on_key_down(cx.listener(|this, e: &KeyDownEvent, _w, cx| this.on_key(e, cx)))
            .child(
                div()
                    .flex()
                    .justify_between()
                    .child(div().text_size(px(18.0)).child(format!("{}  {title}", self.which)))
                    .child(div().text_color(c(FAINT)).child(format!(
                        "{}   1 to 8 scene   space run/pause   s step   r again",
                        if self.running { "running" } else { "paused" }
                    ))),
            )
            .child(div().text_color(c(DIM)).child(about))
            .child(div().p(px(12.0)).bg(c(PANEL)).child(chart))
            .child(legends)
            .child(div().flex().flex_wrap().gap(px(26.0)).children(facts))
    }
}

fn main() {
    // goo-view [1..8] [--ahead N] [--quiet]: the scene to open on; --quiet opens the window without taking the keyboard
    let args: Vec<String> = std::env::args().skip(1).collect();
    let which: u8 = args
        .first()
        .and_then(|a| a.parse().ok())
        .filter(|n| (1..=8).contains(n))
        .unwrap_or(8);
    let quiet = args.iter().any(|a| a == "--quiet");
    let ahead: Option<usize> = args
        .iter()
        .position(|a| a == "--ahead")
        .and_then(|i| args.get(i + 1))
        .and_then(|n| n.parse().ok());
    if args.iter().any(|a| a == "--check") {
        // every scene to its end without a window: that it gets there, and that no amount is below nothing or not
        // a number on the way. (A scene was once handed over that had only been looked at early on.)
        let sound = |least: f64| {
            if least.is_finite() && least >= 0.0 {
                "sound"
            } else {
                "NOT SOUND"
            }
        };
        let mut d = Drying::new();
        while !d.done() {
            d.step();
        }
        let least = d.water.iter().copied().fold(f64::INFINITY, f64::min);
        println!(
            "scene 1 after {:.0} s: {}; water left {:.4} um",
            d.time,
            sound(least),
            least * 1e6
        );
        for (which, mut m) in [(2, Meeting::ideal()), (3, Meeting::unequal())] {
            let mut least = f64::INFINITY;
            for _ in 0..400 {
                m.step();
                least = m.coarse.iter().flatten().copied().fold(least, f64::min);
            }
            println!(
                "scene {which} after {:.0} s: {}; {:.2} % from the law; steps shortened {}",
                m.time,
                sound(least),
                100.0 * m.distance(),
                m.shortened
            );
        }
        let mut d = Tiled::drops();
        let mut least = f64::INFINITY;
        for _ in 0..3000 {
            d.tick(Duration::ZERO, 1);
            least = least.min(d.least());
        }
        println!(
            "scene 4 after {:.0} s: {}; totals changed by {:.1e}; steps shortened {}",
            d.time,
            sound(least),
            d.drift(),
            d.shortened
        );
        let mut d = Tiled::wash();
        let mut least = f64::INFINITY;
        for _ in 0..3000 {
            d.tick(Duration::ZERO, 1);
            least = least.min(d.least());
        }
        println!(
            "scene 5 after {:.0} s: {}; totals changed by {:.1e}; steps shortened {}",
            d.time,
            sound(least),
            d.drift(),
            d.shortened
        );
        let mut d = Dries::new();
        let mut least = f64::INFINITY;
        while !d.done() {
            d.step();
            least = least.min(d.checks().0);
        }
        let (_, gum, pigment) = d.checks();
        println!(
            "scene 6 after {:.0} s: {}; water left {:.1} %; a cell's gum arabic changed by {gum:.1e} of what it was laid with at most, its pigment by {pigment:.1e}; diffusion's steps shortened {}",
            d.time,
            sound(least),
            100.0 * d.water_left(),
            d.shortened
        );
        let began = std::time::Instant::now();
        let mut d = Painted::new();
        println!(
            "scene 7 takes {:.1} s to set up (its pigments' tables)",
            began.elapsed().as_secs_f64()
        );
        let first = d.picture();
        let started = d.looked;
        let mut least = f64::INFINITY;
        while !d.done() {
            d.step();
            least = least.min(d.least());
        }
        let last = d.picture();
        let show = |p: &[[u8; 3]], x: usize, y: usize| format!("{:?}", p[y * d.side + x]);
        println!(
            "scene 7 after {:.0} s: {}; water left {:.1} %; diffusion's steps shortened {}; the picture took {:.0} ms at the start ({} cells worked) and {:.0} ms at the end ({}); wash {} -> {}, stroke {} -> {}, white ring {} -> {}",
            d.time, sound(least), 100.0 * d.water_left(), d.shortened, started.0, started.1, d.looked.0, d.looked.1,
            show(&first, 10, 10), show(&last, 10, 10), show(&first, 52, 58), show(&last, 52, 58), show(&first, 100, 124), show(&last, 100, 124)
        );
        // scene 8: the same painting under a lamp; its picture at the start and at the end
        let mut d = Painted::under_a_lamp();
        let first = d.picture();
        let started = d.looked;
        while !d.done() {
            d.step();
        }
        let last = d.picture();
        let brightest = |p: &[[u8; 3]]| {
            p.iter()
                .map(|c| c[0] as u32 + c[1] as u32 + c[2] as u32)
                .max()
                .unwrap_or(0)
                / 3
        };
        let show = |p: &[[u8; 3]], x: usize, y: usize| format!("{:?}", p[y * d.side + x]);
        println!(
            "scene 8: the picture took {:.0} ms at the start ({} cells worked) and {:.0} ms at the end ({}); wash {} -> {}, stroke's middle {} -> {}, white ring {} -> {}; the brightest cell {} -> {} of 255",
            started.0, started.1, d.looked.0, d.looked.1,
            show(&first, 10, 10), show(&last, 10, 10), show(&first, 52, 58), show(&last, 52, 58), show(&first, 100, 124), show(&last, 100, 124), brightest(&first), brightest(&last)
        );
        return;
    }
    if args.iter().any(|a| a == "--time") {
        // how long a step of each scene takes, without a window
        for which in 1..=8u8 {
            let mut v = scene(which);
            let t = std::time::Instant::now();
            for _ in 0..5 {
                match &mut v {
                    Scene::Drying(d) => d.step(),
                    Scene::Meeting(m) => m.step(),
                    Scene::Drops(d) => d.tick(Duration::ZERO, 1),
                    Scene::Wash(d) => d.tick(Duration::ZERO, 1),
                    Scene::Dries(d) => d.step(),
                    Scene::Painted(d) => d.step(),
                }
            }
            println!("scene {which}: {:.1} ms a step", t.elapsed().as_secs_f64() * 200.0);
        }
        return;
    }
    application().run(move |cx: &mut App| {
        cx.on_action(|_: &Quit, cx| cx.quit());
        cx.bind_keys([KeyBinding::new("cmd-q", Quit, None)]);
        cx.set_menus([Menu::new("goo view").items([MenuItem::action("Quit goo view", Quit)])]);
        cx.on_window_closed(|cx, _| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();
        let bounds = Bounds::centered(None, size(px(1180.0), px(880.0)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some("goo view".into()),
                    ..Default::default()
                }),
                app_id: Some("dev.goo.view".into()),
                ..Default::default()
            },
            move |window, cx| cx.new(|cx| View::new(window, cx, which, ahead)),
        )
        .expect("open the window");
        if !quiet {
            cx.activate(true);
        }
    });
}
